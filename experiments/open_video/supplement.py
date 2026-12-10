"""Audit the reproducible supplementary Wikimedia Commons video candidates."""
import argparse
from collections import Counter
from pathlib import Path
import re
from urllib.parse import urljoin

from experiments.gemma.validate import json_digest, read_json
from experiments.longitudinal.acquire_wikimedia import get_json
from experiments.open_video.audit import CHANNELS, COMMONS, plain
from reelgpt.run import write_json

REVIEW = Path(__file__).with_name("supplement_review.json")


def fetch_timedtext(titles):
    if not titles:
        return {}
    res = get_json({
        "action": "query", "format": "json", "formatversion": "2",
        "titles": "|".join(titles),
        "prop": "revisions", "rvprop": "ids|timestamp|user|comment|content", "rvslots": "main",
    })
    out = {}
    for page in res["query"]["pages"]:
        if "revisions" in page:
            rev = page["revisions"][0]
            out[page["title"]] = {
                "pageid": page["pageid"],
                "revid": rev["revid"],
                "timestamp": rev["timestamp"],
                "user": rev["user"],
                "comment": rev.get("comment", ""),
                "content": rev["slots"]["main"]["content"],
            }
    return out


def audit_supplement(candidates, review):
    decisions = {pid: ("eligible", val[4]) for pid, val in review["eligible"].items()}
    for status in ("provisional", "held"):
        for pids, reason in review[status]:
            for pid in pids.split():
                decisions[pid] = (status, reason)
    cand_pids = [str(c["page"]["pageid"]) for c in candidates]
    if Counter(decisions.keys()) != Counter(cand_pids):
        raise ValueError(
            f"Supplement review mismatch: extra={set(decisions) - set(cand_pids)}, "
            f"missing={set(cand_pids) - set(decisions)}"
        )

    needed_tt = [val[3] for val in review["eligible"].values() if val[3]]
    tt_data = fetch_timedtext(needed_tt)
    subtitles_out = {}
    records = []

    for idx, cand in enumerate(candidates, 1):
        page = cand["page"]
        pid = str(page["pageid"])
        vi = page["videoinfo"][0]
        current = page["revisions"][0]
        metadata = {k: v["value"] for k, v in vi.get("extmetadata", {}).items()}
        markup = current["slots"]["main"]["content"]
        status, reason = decisions[pid]
        eid = f"wm-supp-{idx:02d}-{vi['sha1'][:12]}"

        category, channels, language, tt_title, _ = review["eligible"].get(pid, (None, [], None, None, None))
        lic_short = metadata.get("LicenseShortName")
        lic_url = metadata.get("LicenseUrl")
        if lic_short == "Public domain" and not lic_url:
            lic_url = "https://creativecommons.org/publicdomain/mark/1.0/"
        if status == "eligible" and (not lic_url or not channels):
            raise ValueError(f"Eligible supplementary file lacks licence URL or channels: {eid}")

        source_line = re.search(r"(?im)^\|\s*source\s*=\s*([^\n]+)", markup)
        review_lines = [line.strip() for line in markup.splitlines()
                        if ("review" in line.lower() and "{{" in line)]
        tt_record = None
        if tt_title:
            if tt_title not in tt_data:
                raise ValueError(f"Missing approved TimedText page: {tt_title}")
            tt = tt_data[tt_title]
            subtitles_out[eid] = tt["content"]
            tt_record = {
                "title": tt_title,
                "pageid": tt["pageid"],
                "revid": tt["revid"],
                "revision_url": urljoin(COMMONS, f"w/index.php?oldid={tt['revid']}"),
                "timestamp": tt["timestamp"],
                "user": tt["user"],
                "comment": tt["comment"],
                "content_sha256": json_digest(tt["content"]),
            }

        records.append({
            "id": eid,
            "source": "Wikimedia Commons",
            "cohort": "supplementary",
            "discovery_query": cand["query"],
            "source_id": page["pageid"],
            "title": page["title"],
            "page_url": vi["descriptionurl"],
            "asset_url": vi["url"].split("?")[0],
            "file_uploaded_at": vi["timestamp"],
            "file_sha1": vi["sha1"],
            "file_size_bytes": vi["size"],
            "duration_s": vi.get("duration"),
            "mime": vi.get("mime"),
            "artist": plain(metadata.get("Artist", "")),
            "credit": plain(metadata.get("Credit", "")),
            "current_revision_url": urljoin(COMMONS, f"w/index.php?oldid={current['revid']}"),
            "current_revision_sha256": json_digest(markup),
            "media_licence": lic_short,
            "media_licence_marker": metadata.get("License"),
            "media_licence_url": lic_url,
            "original_source_reference": source_line[1] if source_line else None,
            "licence_review_markers": review_lines,
            "available_timedtext": cand.get("timedtext", []),
            "approved_timedtext": tt_record,
            "catalogue_description_sha256": json_digest(metadata.get("ImageDescription")),
            "description_role": "separate page metadata; not selected for training",
            "status": status,
            "reason": reason,
            "category": category,
            "channels": {
                ch: "private_training_candidate" if ch in channels else "excluded_or_absent"
                for ch in CHANNELS
            },
            "language_evidence": language,
        })
    return {
        "date": review["date"],
        "purpose": review["purpose"],
        "queries": review["queries"],
        "technical_bounds": review["technical_bounds"],
        "status_counts": dict(Counter(r["status"] for r in records)),
        "records": records,
    }, subtitles_out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path(".local/open-video"))
    parser.add_argument("--output", type=Path, default=Path("results/open-video"))
    args = parser.parse_args()
    candidates = read_json(args.workspace / "supp-candidates.json")
    audited, subtitles = audit_supplement(candidates, read_json(REVIEW))
    write_json(args.output / "commons-supplement-audit.json", audited)
    write_json(args.workspace / "supp-subtitles.json", subtitles)
    print("Audited supplementary Commons:", audited["status_counts"])


if __name__ == "__main__":
    main()
