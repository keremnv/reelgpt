"""Join the frozen E02 matrix with the public origin checks and item review."""

import argparse
from collections import Counter
import json
from pathlib import Path
from urllib.parse import urlsplit

from experiments.gemma.e02.build_matrix import CORPUS
from experiments.gemma.followup.prepare import MATRIX
from reelgpt.run import digest, write_json

NOTES = Path(__file__).with_name("permission-notes.json")
ORIGIN = Path("results/gemma/e02/preflight-origin-claims.json")
OUTPUT = Path("results/gemma/e02/preflight-permissions.json")
SCOPE = "Private research training and necessary private retention of the exact selected text and checkpoints, with attribution. Review before external distribution."


def build():
    corpus = CORPUS / "corpus.jsonl"
    matrix, meta, notes = [json.loads(p.read_text()) for p in (MATRIX, ORIGIN, NOTES)]
    source_sha = digest(corpus)
    if source_sha != matrix["corpus_sha256"] or source_sha != meta["source_sha256"]:
        raise ValueError("Archived corpus digest differs")
    ordered = matrix["ordered_experiences"]
    sources = [json.loads(line) for line in corpus.read_text().splitlines()]
    ids = [row["id"] for row in ordered]
    if len(ids) != 63 or len(set(ids)) != 63 or ids != [row["experience_id"] for row in sources]:
        raise ValueError("Archived 63-item schedule differs")
    if ids != [row["id"] for row in meta["records"]] or {key[3:6] for key in ids} != notes.keys():
        raise ValueError("Permission evidence does not cover the same schedule")
    records = []
    for row, source, current in zip(ordered, sources, meta["records"], strict=True):
        key = row["id"]
        provider = source["provenance"]
        if row["source_url"] != provider["url"] or row["declared_licence"] != provider["license"]:
            raise ValueError(f"Source provenance differs for {key}")
        claim = notes[key[3:6]]
        eligible = isinstance(claim, dict)
        if eligible and not all(current.get(k) for k in ("uuid_matches", "id_matches_archive", "label_matches_archive")):
            raise ValueError(f"Corroborate changed origin for {key} before clearing it")
        origin_host = urlsplit(provider["url"]).netloc
        records.append({
            "experience_id": key,
            "frozen_exposure": row["exposure"],
            "source_uuid": provider["uuid"],
            "source_url": provider["url"],
            "source_metadata_url": f"https://{origin_host}/api/v1/videos/{provider['uuid']}",
            "publisher_account": provider["account"],
            "publisher_channel": provider["channel"],
            "archive_licence_claim": row["declared_licence"],
            "live_origin_claim": current,
            "prior_permission_status": row["permission_status"],
            "selected_channel_counts": row["selected_channel_counts"],
            "sidecar_availability_at_ingestion": source["extraction"]["subtitle_source"],
            "observations_sha256": row["observations_sha256"],
            "media_sha256": row["media_sha256"],
            "training_eligible": eligible,
            "applicable_permission_evidence": claim if eligible else None,
            "exclusion_reason": None if eligible else claim,
        })
    eligible = [row["experience_id"] for row in records if row["training_eligible"]]
    return {
        "permission_gate": "passed" if len(eligible) == 63 else "blocked",
        "approved_for_e02_execution": False,
        "cleared_scope": SCOPE,
        "archived_matrix_sha256": digest(MATRIX),
        "corpus_sha256": source_sha,
        "origin_claims_sha256": digest(ORIGIN),
        "review_notes_sha256": digest(NOTES),
        "counts": {"reviewed": len(records), "eligible": len(eligible), "excluded": len(records) - len(eligible)},
        "archived_licence_counts": dict(Counter(row["declared_licence"] for row in ordered)),
        "cleared_subset_in_frozen_order_for_review": eligible,
        "records": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    write_json(parser.parse_args().output, build())
