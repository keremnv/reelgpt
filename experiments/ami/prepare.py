"""Create a private chronological AMI transcript bundle from the official release."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
from itertools import groupby
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from transformers import AutoTokenizer

from experiments.stage1.audit_ami import EVAL, MAX_WORDS, MIN_WORDS, RELEASE_SHA, TRAIN, WINDOW_SECONDS, select
from reelgpt.run import digest, write_json

ARCHIVE_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
RIGHTS_URL = "https://groups.inf.ed.ac.uk/ami/corpus/license.shtml"
ATTRIBUTION = "AMI Meeting Corpus, AMI Consortium"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
CHECKSUMS = Path(__file__).resolve().parents[2] / "infra/ami/qwen.sha256"
TOKENIZER_FILES = {"config.json", "merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json"}
WINDOWS, HELD_OUT = 320, 16
NITE = "{http://nite.sourceforge.net/}"
WORD_REF = re.compile(r"(?:#|\.\.)id\(([^)]+)\)")
SPEECH_FILES = re.compile(r"words/([A-Z]+\d+[a-z]?)\.([A-Z])\.words\.xml")
CONTACT = re.compile(
    r"@|https?\s*:|\b(?:www|dot com|dot org|email|phone number|home address|password|"
    r"credit card|flat number|post\s*code|social security|date of birth|"
    r"diagnosed|birthday|medical record|my surname|full name|"
    r"my (?:wife|husband|son|daughter|family)|domestic abuse)\b|(?:\d[\s().-]*){7,}",
    re.IGNORECASE,
)
# Allow public technical names and places, and pronouns that are capitalized mid-sentence.
PUBLIC_TERMS = {
    "ami", "american", "ascii", "bayes", "bayesian", "english", "europe", "european", "french", "german",
    "google", "html", "ieee", "internet", "java", "javas", "linux", "mac", "microsoft", "mpeg", "pc",
    "pdf", "perl", "phoneme", "powerpoint", "python", "realplayer", "sql", "unix", "us", "uk",
    "versa", "windows", "xml", "xslt", "i", "i'm", "i've", "i'd", "i'll", "okay", "ok",
    "ah", "huh", "kay", "mm", "ooh", "oh", "uh", "um", "yeah", "ye",
    "camtasia", "celp", "d_c_t_", "f_f_t_", "gaussian", "h_m_m_", "icsi", "idiap", "l_p_c_",
    "matlab", "m_f_c_c_", "m_f_c_c_s", "n_x_t_", "nite", "p_l_p_", "p_l_s_a_", "x_m_l_",
}
PERSON_NAMES = re.compile(
    r"\b(?:steve|steven|stephen|renals|john|jonathan|james|david|andrew|michael|"
    r"peter|paul|martin|matthew|mike|daniel|danielle|simon|robert|richard|"
    r"mary|helen|anna|sarah|sara|emma|jane|kate|karen|susan|nicola|"
    r"linda|laura|lucy|alice|maria|fabien|herve|hervé|jean|pierre|"
    r"sean|darren|garry|janet|catherine|christine|julie|julian|"
    r"francois|françois|emmanuel|karim|ted|dave|hynek|jasmine|olivier)\b",
    re.IGNORECASE,
)
PHRASE_WORD = re.compile(r"\b[\w]+(?:['’][\w]+)*\b")
STARTER = set("""
a about absolutely actually after ah again all alright also although am an and anyway apparently are as at basically because before
but by can certainly come could did do does don't done down each either even exactly fairly first for from get
going good great had has have he her here hey hi him his hmm how i if in indeed instead is it just keep kinda
know let let's like look makes maybe mean might more most much must my never next no nobody nope not nothing
now of oh okay ok on once one only or otherwise our out over perhaps please pretty probably quite rather
really right same say see she should since so some someone something sorry sure take tell than thanks that the
their them then there these they this those though through time to too try two uh um under until up use very was
we we're we'll we've well were what whatever when where which while who why will with would yeah yep yes yet you you're you've your zero
""".split())


def render(entries):
    text = ""
    for _, token, punctuation in entries:
        text += ("" if punctuation or not text else " ") + token
    return text


def channel_fragments(archive, source, segments):
    nodes = list(ET.fromstring(archive.read(source)))
    indexed = {node.get(f"{NITE}id"): idx for idx, node in enumerate(nodes)}
    mapped = set()
    for segment in ET.fromstring(archive.read(segments)).findall("segment"):
        fragments = defaultdict(list)
        for pointer in segment.findall(f"{NITE}child"):
            ids = WORD_REF.findall(pointer.attrib["href"])
            if len(ids) not in (1, 2) or any(ident not in indexed for ident in ids):
                raise ValueError(f"Malformed word pointer in {segments}")
            mapped.update(range(indexed[ids[0]], indexed[ids[-1]] + 1))
        for index in sorted(mapped):
            word = nodes[index]
            if word.tag != "w" or not word.text or not word.text.strip():
                continue
            start = float(word.get("starttime", "nan"))
            if not math.isfinite(start) or start < 0:
                continue
            fragments[int(start // WINDOW_SECONDS)].append((start, word.text.strip(), word.get("punc") == "true"))
        mapped.clear()
        for window, entries in fragments.items():
            if any(not punct for _, _, punct in entries):
                yield window, entries


def unusual_capital(fragments):
    suspicious = []
    for _, _, entries in fragments:
        begins_sentence = True
        for _, token, punct in entries:
            if punct:
                begins_sentence |= token in (".", "?", "!")
                continue
            word = PHRASE_WORD.search(token)
            if word:
                word = word.group()
                canonical = word.casefold().replace("’", "'").removesuffix("'s")
                accepted = canonical in PUBLIC_TERMS or (begins_sentence and canonical in STARTER)
                if word[0].isupper() and not accepted:
                    suspicious.append(canonical)
            begins_sentence = False
    return suspicious


def candidates(archive, meeting, tokenizer, excluded, counts, excluded_terms, *, partition):
    observations = defaultdict(list)
    observation = meeting.attrib["observation"]
    agents = {speaker.get("nxt_agent"): speaker.get("global_name") for speaker in meeting.findall("speaker")}
    sources = [path for path in archive.namelist()
               if (match := SPEECH_FILES.fullmatch(path)) and match[1] == observation]
    if not sources or any(not agents.get(SPEECH_FILES.fullmatch(source)[2]) for source in sources):
        counts["missing_speaker_provenance_meetings"] += 1
        return []
    for source in sorted(sources):
        _, agent = SPEECH_FILES.fullmatch(source).groups()
        segments = f"segments/{observation}.{agent}.segments.xml"
        for window, entries in channel_fragments(archive, source, segments):
            observations[window].append((entries[0][0], agent, entries))
    results = []
    for window, fragments in sorted(observations.items()):
        counts["windows_with_words"] += 1
        fragments.sort(key=lambda part: (part[0], part[1]))
        count = sum(not punct for _, _, entries in fragments for _, _, punct in entries)
        if not MIN_WORDS <= count <= MAX_WORDS:
            counts["word_count"] += 1
            continue
        key = f"ami-{observation}-{window * WINDOW_SECONDS:05d}"
        if key in excluded:
            counts["operator_exclusion"] += 1
            continue
        turns = [(agent, " ".join(render(entries) for _, _, entries in parts))
                 for agent, parts in groupby(fragments, key=lambda part: part[1])]
        spoken = "\n".join(text for _, text in turns)
        if CONTACT.search(spoken) or PERSON_NAMES.search(spoken):
            counts["privacy_pattern"] += 1
            continue
        caps = unusual_capital(fragments)
        if caps:
            counts["ambiguous_capitalization"] += 1
            excluded_terms.update(set(caps))
            continue
        text = "\n".join(f"{agent}: {turn}" for agent, turn in turns)
        token_count = len(tokenizer.encode(text, add_special_tokens=False))
        if token_count > 256:
            counts["model_token_limit"] += 1
            continue
        counts["eligible"] += 1
        results.append({
            "experience_id": key, "phase": observation, "partition": partition,
            "start_s": window * WINDOW_SECONDS, "end_s": (window + 1) * WINDOW_SECONDS,
            "target_text": text, "target_tokens": token_count, "source_word_count": count, "turns": len(turns),
            "speakers": len({agent for agent, _ in turns}), "rights_ref": "ami-manual-cc-by-4.0",
            "filler": bool(re.search(r"\b(?:uh|um|erm|er)\b", spoken, re.IGNORECASE)),
        })
    return results


def balanced_selection(by_meeting, n):
    active = [(meeting, rows) for meeting, rows in by_meeting.items() if rows]
    if sum(len(rows) for _, rows in active) < n:
        raise ValueError(f"Only {sum(len(rows) for _, rows in active)} eligible windows for a target of {n}")
    allocations = dict.fromkeys((meeting for meeting, _ in active), 0)
    for _ in range(n):
        meeting, _ = min(((meeting, rows) for meeting, rows in active if allocations[meeting] < len(rows)),
                         key=lambda pair: (allocations[pair[0]], pair[0]))
        allocations[meeting] += 1
    return [rows[((2 * index + 1) * len(rows)) // (2 * allocations[meeting])]
            for meeting, rows in active for index in range(allocations[meeting])]


def chronological(node):
    return datetime.strptime(node.attrib["dateOnly"], "%d-%m-%Y"), node.attrib["observation"]


def verify_tokenizer(directory):
    pinned = dict((name, value) for value, name in (line.split() for line in CHECKSUMS.read_text().splitlines()))
    for name in TOKENIZER_FILES:
        if digest(directory / name) != pinned[name]:
            raise ValueError(f"Pinned tokenizer checksum mismatch for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--exclusions", type=Path, required=True)
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()
    if digest(args.archive) != RELEASE_SHA:
        raise ValueError("AMI annotation release checksum mismatch")
    verify_tokenizer(args.tokenizer)
    excluded = set(json.loads(args.exclusions.read_text())["excluded_window_ids"])
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    stats, caps = defaultdict(Counter), Counter()
    with ZipFile(args.archive) as archive:
        licence = archive.read("LICENCE.txt")
        if not (b"CC BY\n4.0" in licence and b"https://creativecommons.org/licenses/by/4.0/" in licence):
            raise ValueError("Unexpected archive licence")
        metadata = ET.fromstring(archive.read("corpusResources/meetings.xml"))
        nonscenario = [node for node in metadata.findall("meeting") if node.get("type") == "nonscenario"]
        groups = {}
        speaker_ids = {}
        for partition, families in (("train", TRAIN), ("heldout", EVAL)):
            meetings = sorted(select(nonscenario, families).values(), key=chronological)
            by_meeting = {node.attrib["observation"]: candidates(
                archive, node, tokenizer, excluded, stats[partition], caps, partition=partition,
            ) for node in meetings}
            rows = balanced_selection(by_meeting, WINDOWS if partition == "train" else HELD_OUT)
            dates = {node.attrib["observation"]: chronological(node)[0].date().isoformat() for node in meetings}
            for row in rows:
                row["recorded_date"] = dates[row["phase"]]
            groups[partition] = rows
            included = {row["phase"] for row in rows}
            speaker_ids[partition] = {
                speaker.get("global_name") for node in meetings if node.get("observation") in included
                for speaker in node.findall("speaker") if speaker.get("global_name")
            }
        if speaker_ids["train"] & speaker_ids["heldout"]:
            raise ValueError("Overlapping speakers across partitions")
    schedule = [{"exposure_index": ordinal, **row} for ordinal, row in enumerate(groups["train"], 1)]
    heldout = groups["heldout"]
    if len({row["target_text"] for row in schedule + heldout}) != len(schedule) + len(heldout):
        raise ValueError("Duplicate text in selected windows")
    args.destination.mkdir(mode=0o700)
    write_json(args.destination / "schedule.json", schedule)
    write_json(args.destination / "heldout.json", heldout)
    files = {name: digest(args.destination / name) for name in ("schedule.json", "heldout.json")}
    metadata = {
        "archive_sha256": RELEASE_SHA, "archive": ARCHIVE_URL, "source_licence": RIGHTS_URL,
        "attribution": ATTRIBUTION, "licence": "CC BY 4.0", "scope": "private transcript research training",
        "transform": "NXT transcriber segments sliced by word start; fragments sorted by start and speaker; speaker channel labels",
        "order": "recording date, observation ID on date ties, then time; uniformly spaced eligible windows per meeting",
        "tokenizer_revision": REVISION, "exclusion_sha256": digest(args.exclusions),
        "train_updates": len(schedule), "supervised_tokens_per_seed": sum(row["target_tokens"] + 1 for row in schedule),
        "heldout_windows": len(heldout), "selected_windows_by_meeting": {
            partition: dict(Counter(row["phase"] for row in rows)) for partition, rows in groups.items()
        },
        "known_speakers_per_partition": {key: len(value) for key, value in speaker_ids.items()},
        "known_speaker_overlap": 0, "screen_counts": {key: dict(value) for key, value in stats.items()}, "files": files,
    }
    write_json(args.destination / "manifest.json", metadata)
    if args.audit:
        write_json(args.audit, {"manifest": metadata, "uncertain_capitalized_terms": caps.most_common(150)})


if __name__ == "__main__":
    main()
