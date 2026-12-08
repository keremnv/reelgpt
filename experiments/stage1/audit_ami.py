"""Measure transcript window coverage in the official AMI manual annotation release."""

import argparse
import math
import re
import statistics
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from reelgpt.run import digest, write_json

RELEASE_SHA = "b56e5babb2496b8795deeeda7e71178d7fbc9963f94276cf2a3f4b56ebbc9f9d"
TRAIN = (
    "EN2001", "EN2003", "EN2004a", "EN2005a", "EN2006", "EN2009",
    "IN1001", "IN1002", "IN1005", "IN1007", "IN1008", "IN1009", "IN1012", "IN1013", "IN1014", "IN1016",
)
EVAL = ("EN2002",)
WINDOW_SECONDS = 30
MIN_WORDS = 30
MAX_WORDS = 140


def words(source):
    for word in ET.fromstring(source).findall("w"):
        if word.get("punc") == "true" or not word.text or not word.text.strip():
            continue
        try:
            start, end = float(word.attrib["starttime"]), float(word.attrib["endtime"])
        except (KeyError, ValueError):
            yield None
            continue
        if not (0 <= start <= end < math.inf):
            yield None
            continue
        yield start, end, word.text.strip().casefold()


def select(meetings, families):
    return {node.get("observation"): node for node in meetings
            if any(node.get("observation").startswith(family) for family in families)}


def speakers(meetings):
    return {speaker.get("global_name") for meeting in meetings.values()
            for speaker in meeting.findall("speaker") if speaker.get("global_name")}


def audit(archive, meetings):
    windows = defaultdict(list)
    invalid = 0
    path_pattern = re.compile(r"words/([A-Z]+\d+[a-z]?)\.([A-Z])\.words\.xml$")
    for path in archive.namelist():
        match = path_pattern.fullmatch(path)
        if not match or match[1] not in meetings:
            continue
        for word in words(archive.read(path)):
            if word is None:
                invalid += 1
                continue
            start, end, value = word
            windows[(match[1], int(start // WINDOW_SECONDS))].append((start, end, match[2], value))

    observations = Counter()
    candidate_sizes = []
    candidate_by_meeting = Counter()
    for (meeting, _), entries in windows.items():
        observations["windows_with_timed_words"] += 1
        if not MIN_WORDS <= len(entries) <= MAX_WORDS:
            continue
        candidate_sizes.append(len(entries))
        candidate_by_meeting[meeting] += 1
        entries.sort()
        if len({speaker for _, _, speaker, _ in entries}) > 1:
            observations["candidate_windows_with_multiple_speakers"] += 1
        if any(a[2] == b[2] and a[3] == b[3] for a, b in zip(entries, entries[1:])):
            observations["candidate_windows_with_adjacent_word_repetition"] += 1
        if any(value in {"uh", "um", "erm", "er"} for _, _, _, value in entries):
            observations["candidate_windows_with_filler"] += 1
    return {
        "candidate_windows": len(candidate_sizes), "candidate_transcript_words": sum(candidate_sizes),
        "median_words": statistics.median(candidate_sizes) if candidate_sizes else None,
        "timed_observations": len({meeting for meeting, _ in windows}), "bad_word_times": invalid,
        "counts": dict(observations), "candidate_windows_by_meeting": dict(sorted(candidate_by_meeting.items())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if digest(args.archive) != RELEASE_SHA:
        raise ValueError("AMI annotation release checksum mismatch")
    with ZipFile(args.archive) as archive:
        metadata = ET.fromstring(archive.read("corpusResources/meetings.xml"))
        meetings = [node for node in metadata.findall("meeting") if node.get("type") == "nonscenario"]
        train, heldout = select(meetings, TRAIN), select(meetings, EVAL)
        train_speakers, heldout_speakers = speakers(train), speakers(heldout)
        write_json(args.output, {
            "purpose": "coverage audit only", "source": "AMI manual annotation archive",
            "archive_sha256": RELEASE_SHA, "licence": "CC BY 4.0", "window_seconds": WINDOW_SECONDS,
            "candidate_word_range": [MIN_WORDS, MAX_WORDS],
            "train_partition": audit(archive, train),
            "heldout_partition": audit(archive, heldout),
            "known_speakers": {"train": len(train_speakers), "heldout": len(heldout_speakers),
                               "overlap": len(train_speakers & heldout_speakers)},
        })


if __name__ == "__main__":
    main()
