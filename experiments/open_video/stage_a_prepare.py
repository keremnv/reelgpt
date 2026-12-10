"""Prepare and verify the immutable Stage A open-video payload and text-free manifest."""

import argparse
import hashlib
import shutil
from pathlib import Path

from experiments.gemma.e01.prepare import G1, HISTORICAL, MODEL_HASHES, encode_window, verify_metadata
from experiments.gemma.e02.build_matrix import ARMS, assemble
from experiments.gemma.validate import json_digest, read_json
from reelgpt.run import digest, write_json

CORPUS = Path("results/open-video/corpus.json")
SELECTION = Path("results/open-video/selection.json")
PROBES = Path("experiments/open_video/probes.json")
PROTOCOL = Path("experiments/open_video/stage_a_protocol.json")


def verify_probe_battery(probes, protocol):
    all_ids = [row["id"] for group in probes["prompts"].values() for row in group]
    order = protocol["evaluation"]["greedy_batch_order"]
    if len(all_ids) != protocol["evaluation"]["expected_greedy_prompts"] or len(all_ids) != len(set(all_ids)):
        raise ValueError("Frozen probe battery prompt count or uniqueness mismatch")
    if set(order) != set(all_ids) or len(order) != len(all_ids):
        raise ValueError("Stage A greedy_batch_order does not match frozen probe IDs")
    sampled = [row["id"] for group in probes["prompts"].values() for row in group if row.get("sample")]
    if len(sampled) != protocol["evaluation"]["expected_sampled_prompts"]:
        raise ValueError("Stage A sampled prompt count mismatch")
    return all_ids, sampled


def build_retention_probes(ordered_ids, corpus_by_id, obs_dir, tokenizer, context):
    """Pin the first retained observation per available channel (>=8 tokens, or fallback for tiny captions)."""
    probes = []
    for ordinal, eid in enumerate(ordered_ids, 1):
        obs_path = obs_dir / f"{eid}.json"
        if not obs_path.is_file():
            raise ValueError(f"Missing private observation file: {obs_path}")
        if digest(obs_path) != corpus_by_id[eid]["private_observation_file_sha256"]:
            raise ValueError(f"Private observation digest mismatch: {eid}")
        obs = read_json(obs_path)
        approved = obs["processed"]
        _, groups = assemble(approved["extraction"], approved["media"]["duration_s"], legacy_containment=False)
        half = "early" if ordinal <= 9 else "late"
        added_ge8 = False
        fallback = None
        for channel in ("caption", "speech", "ocr"):
            for text, _ in groups[channel]:
                ids = tokenizer.encode(text, add_special_tokens=False)
                if not ids:
                    continue
                if len(ids) >= 8:
                    ex = encode_window(text, tokenizer, context - 2, context)
                    probes.append({
                        "probe_id": f"ret-{ordinal:02d}-{eid}-{channel}",
                        "experience_id": eid,
                        "exposure_index": ordinal,
                        "half": half,
                        "channel": channel,
                        "under_8_tokens": False,
                        "observation_sha256": hashlib.sha256(text.encode()).hexdigest(),
                        "text_tokens": len(ids),
                        "prefix_tokens": min(16, len(ids) - 2),
                        "sequence_tokens": len(ex["input_ids"]),
                        "supervised_tokens": ex["supervised_tokens"],
                        "tokens_sha256": json_digest(ex),
                        "example": ex,
                    })
                    added_ge8 = True
                    break
                if fallback is None and len(ids) >= 3:
                    fallback = (channel, text, ids)
        if not added_ge8:
            if fallback is None:
                raise ValueError(f"Could not construct retention probe for {eid}")
            channel, text, ids = fallback
            ex = encode_window(text, tokenizer, context - 2, context)
            probes.append({
                "probe_id": f"ret-{ordinal:02d}-{eid}-{channel}",
                "experience_id": eid,
                "exposure_index": ordinal,
                "half": half,
                "channel": channel,
                "under_8_tokens": True,
                "observation_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "text_tokens": len(ids),
                "prefix_tokens": max(1, min(2, len(ids) - 2)),
                "sequence_tokens": len(ex["input_ids"]),
                "supervised_tokens": ex["supervised_tokens"],
                "tokens_sha256": json_digest(ex),
                "example": ex,
            })
    return probes


def validate_inputs(payload, tokenizer):
    """Fail-closed validation executed both locally after prepare and on the GPU worker."""
    manifest = read_json(payload / "manifest.json")
    protocol = read_json(PROTOCOL)
    g1 = read_json(G1)
    probes = read_json(PROBES)
    verify_probe_battery(probes, protocol)
    files = {"arms.json", "heldout.json"}
    if manifest["experiment"] != protocol["experiment"] or manifest["protocol"] != protocol:
        raise ValueError("Unapproved Stage A protocol")
    if manifest["foundation"] != g1["foundation"]:
        raise ValueError("Foundation differs from G1 protocol")
    if {p.name for p in payload.iterdir()} != {"manifest.json", *files}:
        raise ValueError("Unexpected Stage A payload files")
    expected_locks = {str(p): digest(p) for p in (G1, PROTOCOL, PROBES, MODEL_HASHES)}
    if manifest["protocol_files"] != expected_locks:
        raise ValueError("Frozen protocol, probe or model-hash checksum differs")
    for name in files:
        if digest(payload / name) != manifest["payload_files"][name]:
            raise ValueError(f"Payload file checksum differs: {name}")
    arms_data = read_json(payload / "arms.json")
    heldout = read_json(payload / "heldout.json")
    if digest(payload / "heldout.json") != manifest["expected_ami_heldout_sha256"]:
        raise ValueError("AMI held-out file checksum differs from frozen lock")

    context = manifest["model_context"]
    if len(manifest["exposure_order"]) != protocol["expected_exposures"]:
        raise ValueError("Unexpected Stage A exposure count")
    if set(arms_data["arms"]) != set(protocol["arms"]):
        raise ValueError("Stage A arm set mismatch")

    encoded_arms = {}
    for arm, arm_name in protocol["arms"].items():
        rows = arms_data["arms"][arm]
        if [r["experience_id"] for r in rows] != manifest["exposure_order"]:
            raise ValueError(f"Arm {arm} order differs from frozen exposure_order")
        examples = [r["example"] for r in rows]
        if json_digest(examples) != manifest["arm_tokens_sha256"][arm]:
            raise ValueError(f"Arm {arm} token sequence digest mismatch")
        total = sum(ex["supervised_tokens"] for ex in examples)
        mid = sum(ex["supervised_tokens"] for ex in examples[:9])
        longest = max(len(ex["input_ids"]) for ex in examples)
        expected = protocol["expected_supervised_tokens"][arm]
        if (total, mid, longest) != (expected["total"], expected["midpoint_9"], expected["max_sequence_tokens"]):
            raise ValueError(f"Arm {arm} token audit mismatch: {(total, mid, longest)} vs {expected}")
        for row, meta in zip(rows, manifest["arms"][arm]["exposures"], strict=True):
            ex = row["example"]
            if (
                row["experience_id"] != meta["experience_id"]
                or len(ex["input_ids"]) != meta["sequence_tokens"]
                or ex["supervised_tokens"] != meta["supervised_tokens"]
                or json_digest(ex) != meta["tokens_sha256"]
                or ex["input_ids"][0] != tokenizer.bos_token_id
                or ex["input_ids"][-1] != tokenizer.eos_token_id
                or ex["labels"][0] != -100
                or ex["labels"][1:] != ex["input_ids"][1:]
                or len(ex["input_ids"]) > context
            ):
                raise ValueError(f"Arm {arm} exposure contract mismatch on {row['experience_id']}")
        encoded_arms[arm] = examples

    retention = arms_data["retention_probes"]
    if len(retention) != len(manifest["retention_probes"]):
        raise ValueError("Retention probe count mismatch")
    for probe, meta in zip(retention, manifest["retention_probes"], strict=True):
        if (
            probe["probe_id"] != meta["probe_id"]
            or probe["experience_id"] != meta["experience_id"]
            or probe["prefix_tokens"] != meta["prefix_tokens"]
            or json_digest(probe["example"]) != meta["tokens_sha256"]
        ):
            raise ValueError(f"Retention probe mismatch: {probe['probe_id']}")

    held_examples = [encode_window(row["target_text"], tokenizer, context - 2, context) for row in heldout]
    if json_digest(held_examples) != manifest["heldout_tokens_sha256"]:
        raise ValueError("AMI held-out token digest mismatch")

    return manifest, encoded_arms, retention, heldout, held_examples


def prepare(workspace, model_dir, ami_heldout, output, published):
    from transformers import PreTrainedTokenizerFast

    corpus = read_json(CORPUS)
    selection = read_json(SELECTION)
    protocol = read_json(PROTOCOL)
    g1 = read_json(G1)
    probes = read_json(PROBES)
    verify_probe_battery(probes, protocol)

    if corpus["selection_sha256"] != digest(SELECTION):
        raise ValueError("Corpus selection digest mismatch")
    reps_path = workspace / "representations.json"
    if digest(reps_path) != corpus["private_representations_sha256"]:
        raise ValueError("Private representations digest does not match corpus.json")
    if digest(ami_heldout) != read_json(HISTORICAL)["files"]["heldout.json"]:
        raise ValueError("Supplied AMI heldout.json does not match historical lock")

    context = verify_metadata(model_dir)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(model_dir / "tokenizer.json"),
        bos_token="<bos>", eos_token="<eos>",
    )

    by_id = {r["id"]: r for r in corpus["records"]}
    reps_by_id = {r["id"]: r["representations"] for r in read_json(reps_path)}
    ordered_ids = corpus["proposed_exposure_order"]
    if len(ordered_ids) != protocol["expected_exposures"]:
        raise ValueError(f"Expected {protocol['expected_exposures']} exposures, got {len(ordered_ids)}")

    textless_ids = [r["id"] for r in corpus["records"] if r["status"] == "textless"]
    if len(textless_ids) != 1 or textless_ids[0] in ordered_ids:
        raise ValueError("Verified textless item must be excluded from proposed_exposure_order")

    # Verify all four representations against corpus.json totals and max sequence lengths.
    for arm_key, arm_name in ARMS.items():
        tot_sup = 0
        max_seq = 0
        for eid in ordered_ids:
            rec = by_id[eid]
            if rec["rights_status"] != "eligible" or not rec["has_text"] or rec["accidental_duplicate_of"]:
                raise ValueError(f"Ineligible or duplicate experience in exposure order: {eid}")
            text = reps_by_id[eid][arm_name]
            if not text or hashlib.sha256(text.encode()).hexdigest() != rec["representations"][arm_name]["sha256"]:
                raise ValueError(f"Representation text digest mismatch: {eid} {arm_name}")
            ex = encode_window(text, tokenizer, context - 2, context)
            seq_len = len(ex["input_ids"])
            sup = ex["supervised_tokens"]
            if seq_len != rec["representations"][arm_name]["sequence_tokens"] or sup != rec["representations"][arm_name]["supervised_tokens"]:
                raise ValueError(f"Token count mismatch: {eid} {arm_name}")
            tot_sup += sup
            max_seq = max(max_seq, seq_len)
        expected_arm = corpus["arm_totals"][arm_name]
        if tot_sup != expected_arm["supervised_tokens"] or max_seq != expected_arm["max_sequence_tokens"]:
            raise ValueError(f"Arm {arm_name} totals mismatch: {(tot_sup, max_seq)} vs {expected_arm}")

    # Build private Arm A and Arm C training sequences.
    arms_payload = {}
    arms_manifest = {}
    arm_tokens_sha256 = {}
    for arm_key, arm_name in protocol["arms"].items():
        rows = []
        meta_rows = []
        cum = 0
        for ordinal, eid in enumerate(ordered_ids, 1):
            text = reps_by_id[eid][arm_name]
            ex = encode_window(text, tokenizer, context - 2, context)
            cum += ex["supervised_tokens"]
            rows.append({
                "exposure_index": ordinal,
                "experience_id": eid,
                "representation": arm_name,
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "example": ex,
            })
            meta_rows.append({
                "exposure_index": ordinal,
                "experience_id": eid,
                "representation": arm_name,
                "category": by_id[eid]["category"],
                "source": by_id[eid]["source"],
                "cohort": by_id[eid]["cohort"],
                "status": by_id[eid]["status"],
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "sequence_tokens": len(ex["input_ids"]),
                "supervised_tokens": ex["supervised_tokens"],
                "cumulative_supervised_tokens": cum,
                "tokens_sha256": json_digest(ex),
            })
        arms_payload[arm_key] = rows
        arm_tokens_sha256[arm_key] = json_digest([r["example"] for r in rows])
        arms_manifest[arm_key] = {
            "representation": arm_name,
            "exposures": meta_rows,
            "total_supervised_tokens": cum,
            "midpoint_9_supervised_tokens": meta_rows[8]["cumulative_supervised_tokens"],
            "max_sequence_tokens": max(m["sequence_tokens"] for m in meta_rows),
        }

    retention_full = build_retention_probes(ordered_ids, by_id, workspace / "observations", tokenizer, context)
    retention_meta = [{k: v for k, v in p.items() if k != "example"} for p in retention_full]

    heldout = read_json(ami_heldout)
    held_examples = [encode_window(row["target_text"], tokenizer, context - 2, context) for row in heldout]
    held_meta = [
        {
            "experience_id": row["experience_id"],
            "source_text_sha256": json_digest(row["target_text"]),
            "sequence_tokens": len(ex["input_ids"]),
            "supervised_tokens": ex["supervised_tokens"],
            "tokens_sha256": json_digest(ex),
        }
        for row, ex in zip(heldout, held_examples, strict=True)
    ]

    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    arms_file = output / "arms.json"
    heldout_file = output / "heldout.json"
    write_json(arms_file, {"arms": arms_payload, "retention_probes": retention_full})
    arms_file.chmod(0o600)
    shutil.copyfile(ami_heldout, heldout_file)
    heldout_file.chmod(0o600)

    manifest = {
        "experiment": protocol["experiment"],
        "protocol": protocol,
        "foundation": g1["foundation"],
        "lora": g1["lora"],
        "training": {
            "learning_rate": g1["training"]["learning_rate"],
            "optimizer": g1["training"]["optimizer"],
            "weight_decay": g1["training"]["weight_decay"],
            "attention": g1["training"]["attention"],
            "loss": protocol["loss"],
            "chunk_tokens": protocol["chunk_tokens"],
            "batch_size": 1,
            "replay": False,
            "objective": "raw BOS/EOS (BOS masked, EOS supervised, zero padding, zero truncation)",
        },
        "model_context": context,
        "bos": tokenizer.bos_token_id,
        "eos": tokenizer.eos_token_id,
        "protocol_files": {str(p): digest(p) for p in (G1, PROTOCOL, PROBES, MODEL_HASHES)},
        "source_manifest_hashes": {str(p): digest(p) for p in (CORPUS, SELECTION, HISTORICAL)},
        "expected_ami_heldout_sha256": read_json(HISTORICAL)["files"]["heldout.json"],
        "payload_files": {
            "arms.json": digest(arms_file),
            "heldout.json": digest(heldout_file),
        },
        "private_representations_sha256": corpus["private_representations_sha256"],
        "exposure_order_kind": protocol["exposure_order_kind"],
        "exposure_order": ordered_ids,
        "excluded_textless_ids": textless_ids,
        "all_four_arms_verified": corpus["arm_totals"],
        "arms": arms_manifest,
        "arm_tokens_sha256": arm_tokens_sha256,
        "retention_probes": retention_meta,
        "heldout_order": held_meta,
        "heldout_tokens_sha256": json_digest(held_examples),
        "run_ids": [f"open-video-stage-a-arm-{arm.lower()}-s{seed}" for arm in protocol["arms"] for seed in protocol["seeds"]],
    }
    manifest_file = output / "manifest.json"
    write_json(manifest_file, manifest)
    manifest_file.chmod(0o600)

    # Re-validate from disk using the exact worker validator.
    validate_inputs(output, tokenizer)
    published.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(manifest_file, published)
    print(f"Stage A payload verified and written: {output}")
    print(f"Published text-free manifest: {published} (sha256={digest(published)})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path(".local/open-video"))
    parser.add_argument("--model-dir", type=Path, default=Path(".local/gemma-g0-metadata"))
    parser.add_argument("--ami-heldout", type=Path, default=Path(".local/gemma-e01-payload/heldout.json"))
    parser.add_argument("--output", type=Path, default=Path(".local/open-video/stage-a-payload"))
    parser.add_argument("--published", type=Path, default=Path("results/open-video/stage-a/input-manifest.json"))
    args = parser.parse_args()
    prepare(args.workspace, args.model_dir, args.ami_heldout, args.output, args.published)


if __name__ == "__main__":
    main()
