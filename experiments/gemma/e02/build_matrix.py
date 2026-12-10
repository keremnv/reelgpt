"""Freeze four compatible representations of the verified 63-record archive."""

import argparse
from collections import Counter
from decimal import Decimal
import json
import math
from pathlib import Path
import re

from experiments.gemma.e01.prepare import G1, HISTORICAL, PROBES, verify_metadata
from experiments.gemma.validate import json_digest, read_json
from reelgpt.ingest import format_training_representations, select_training_observations
from reelgpt.run import digest, write_json

CORPUS = Path("corpora/phase2/peertube-ingested")
RIGHTS = Path("docs/stage1-execution-gate.md")
ARMS = {"A": "concat", "B": "labelled", "C": "temporal_order", "D": "temporal_timestamps"}
LABELS = {"caption": "[Caption]", "speech": "[Speech]", "ocr": "[On-screen text]"}
CHECKPOINTS = (0, 10, 25, 50, 63)
SEEDS = (42, 43)


def observed_time(raw, duration):
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw) or raw < 0:
        return None
    if duration is not None and raw > duration:
        return None
    return Decimal(str(raw))


def assemble(extraction, duration, *, legacy_containment=True):
    caption, speech, ocr = select_training_observations(
        extraction["caption"] or "", extraction["speech_merge"]["segments"], extraction["ocr"]["items"],
        legacy_containment=legacy_containment,
    )
    groups = {
        "caption": [(caption, None)] if caption else [],
        "speech": [(s["text"].strip(), observed_time(s.get("start_s"), duration)) for s in speech],
        "ocr": [(o["text"].strip(), observed_time(o.get("first_seen_s"), duration)) for o in ocr],
    }
    plain = {"caption": caption, "speech": " ".join(t for t, _ in groups["speech"]),
             "ocr": "\n".join(t for t, _ in groups["ocr"])}
    texts = {
        "A": "\n\n".join(text for text in plain.values() if text),
        "B": "\n\n".join(f"{LABELS[kind]}\n{text}" for kind, text in plain.items() if text),
    }
    timed = [(when, kind, text) for kind in ("speech", "ocr") for text, when in groups[kind]]
    # Stable sort gives speech priority on equal times and preserves source order among untimed items.
    timed.sort(key=lambda row: (row[0] is None, row[0]))
    for arm in ("C", "D"):
        lines = [f"{LABELS['caption']}\n{caption}"] if caption else []
        for when, kind, text in timed:
            label = LABELS[kind]
            if arm == "D" and when is not None:
                label += f" @{when.normalize():f}s"
            lines.append(f"{label} {text}")
        texts[arm] = "\n".join(lines)
    return texts, groups


def matching(ordered):
    cumulative = {arm: [0, *(row["arms"][arm]["cumulative_supervised_tokens"] for row in ordered)] for arm in ARMS}
    common_max = min(totals[-1] for totals in cumulative.values())
    pairs = []
    for step in CHECKPOINTS:
        target = cumulative["A"][step]
        if target > common_max:
            continue
        arms = {}
        for arm, tokens in cumulative.items():
            exposure = min(range(len(tokens)), key=lambda n: (abs(tokens[n] - target), n))
            arms[arm] = {"exposure": exposure, "supervised_tokens": tokens[exposure],
                         "delta_from_target": tokens[exposure] - target}
        pairs.append({"target_from_A_exposure": step, "target_supervised_tokens": target, "nearest": arms})
    return pairs


def rights_evidence(rows):
    earlier = dict(re.findall(r"^\| (pt-\d{3}) \| (Hold|\*\*Clear\*\*) \|", RIGHTS.read_text(), re.M))
    if len(earlier) != 24:
        raise ValueError("Unexpected PeerTube membership in the later permission audit")
    evidence = {}
    for row in rows:
        key = row["experience_id"]
        status = earlier.get("-".join(key.split("-")[:2]))
        evidence[key] = {
            "permission_status": {"Hold": "specific_rights_hold", "**Clear**": "prior_diagnostic_scope_only",
                                  None: "historical_attribution_claim_only"}[status],
            "declared_licence": row["provenance"]["license"],
            "licence_id": row["provenance"]["license_id"],
            "source_url": row["provenance"]["url"],
            "creator_account": row["provenance"]["account"],
            "download_enabled_at_acquisition": row["provenance"]["download_enabled"],
        }
    return evidence


def build(corpus, model_dir, output):
    from transformers import AutoProcessor

    history = read_json(corpus / "manifest.json")
    source = corpus / "corpus.jsonl"
    if history["corpus_sha256"] != digest(source):
        raise ValueError("PeerTube archive checksum differs")
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    if len(rows) != CHECKPOINTS[-1] or len({r["experience_id"] for r in rows}) != len(rows):
        raise ValueError("E02 must use all 63 unique experiences")
    if any(not r["has_text"] or r["accidental_duplicate_of"] for r in rows):
        raise ValueError("Unexpected archived duplicate or textless item")
    rights = rights_evidence(rows)
    context = verify_metadata(model_dir)
    tokenizer = AutoProcessor.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False).tokenizer
    cumulative = Counter()
    ordered = []
    arm_texts = {arm: [] for arm in ARMS}
    for ordinal, row in enumerate(rows, 1):
        e = row["extraction"]
        views, groups = assemble(e, row["media"].get("duration_s"))
        legacy = format_training_representations(e["caption"] or "", e["speech_merge"]["segments"],
                                                 e["ocr"]["items"], legacy_containment=True)
        if legacy["representations"] != row["representations"] or any(
            views[arm] != legacy["representations"][ARMS[arm]] for arm in ("A", "B")
        ):
            raise ValueError(f"Archived observation selection changed for {row['experience_id']}")
        entry = {
            "id": row["experience_id"], "exposure": ordinal, **rights[row["experience_id"]],
            "media_sha256": row["media"]["media_sha256"], "observations_sha256": json_digest(e),
            "selected_channel_counts": {kind: len(items) for kind, items in groups.items()},
            "untimed_speech_or_ocr": sum(t is None for kind in ("speech", "ocr") for _, t in groups[kind]),
            "arms": {},
        }
        retention = {}
        for kind, items in groups.items():
            for text, _ in items:
                ids = tokenizer.encode(text, add_special_tokens=False)
                if len(ids) >= 8:
                    retention[kind] = {"observation_sha256": json_digest(text), "tokens": len(ids),
                                       "prefix_tokens": min(16, len(ids) - 2)}
                    break
        entry["retention_probes"] = retention
        for arm, view in views.items():
            ids = tokenizer.encode(view, add_special_tokens=False)
            input_ids = [tokenizer.bos_token_id, *ids, tokenizer.eos_token_id]
            if not ids or len(input_ids) > context:
                raise ValueError(f"E02 context limit for {entry['id']} arm {arm}")
            cumulative[arm] += len(ids) + 1
            entry["arms"][arm] = {"text_sha256": json_digest(view), "input_ids_sha256": json_digest(input_ids),
                                  "sequence_tokens": len(input_ids), "supervised_tokens": len(ids) + 1,
                                  "cumulative_supervised_tokens": cumulative[arm]}
            arm_texts[arm].append({"id": entry["id"], "representation": view})
        ordered.append(entry)
    matched = matching(ordered)
    g1 = read_json(G1)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {
        "experiment": "gemma-e02-peertube-representation",
        "execution_status": "awaiting_e01_review_e02_protocol_review_and_item_rights",
        "run_authorized": False,
        "corpus_sha256": digest(source), "corpus_manifest_sha256": digest(corpus / "manifest.json"),
        "rights_evidence_sha256": digest(RIGHTS), "permission_counts": dict(Counter(
            row["permission_status"] for row in ordered)),
        "model": g1["foundation"], "lora": g1["lora"],
        "training": {"learning_rate": g1["training"]["learning_rate"], "objective": "raw BOS/EOS",
                     "optimizer": "persistent AdamW", "replay": False, "weight_decay": 0, "attention": "eager",
                     "max_input_tokens_all_arms": max(v["sequence_tokens"] for row in ordered for v in row["arms"].values()),
                     "model_context": context, "padding": False, "truncation": False},
        "common_heldout_ami_sha256": read_json(HISTORICAL)["files"]["heldout.json"],
        "behaviour_probes_sha256": digest(PROBES), "exposure_matched": list(CHECKPOINTS),
        "token_budget_matched": matched,
        "arms": {arm: {
            "representation": ARMS[arm], "supervised_tokens": cumulative[arm],
            "ordered_representation_sha256": json_digest(arm_texts[arm]),
            "exposures_over_g1_smoke_input_cap": sum(row["arms"][arm]["sequence_tokens"] >
                                                   g1["training"]["max_target_tokens"] + 2 for row in ordered),
            "max_sequence_tokens": max(row["arms"][arm]["sequence_tokens"] for row in ordered),
        } for arm in ARMS},
        "runs": [{"id": f"gemma-e02-{arm.lower()}-s{seed}", "arm": arm, "seed": seed, "exposures": len(rows),
                  "save_at": sorted({*CHECKPOINTS, *(pair["nearest"][arm]["exposure"] for pair in matched)})}
                 for arm in ARMS for seed in SEEDS],
        "ordered_experiences": ordered,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    build(**vars(parser.parse_args()))
