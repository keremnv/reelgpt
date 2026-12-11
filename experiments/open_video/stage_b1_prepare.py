"""Prepare and verify the immutable Stage B.1 LoRA-architecture payload and manifest."""

import argparse
from pathlib import Path
import shutil

from experiments.gemma.e01.prepare import G1, HISTORICAL, MODEL_HASHES, encode_window, verify_metadata
from experiments.gemma.validate import json_digest, read_json
from experiments.open_video.stage_a2_prepare import PROBES, verify_stage_a2_probes
from reelgpt.run import digest, write_json

PROTOCOL = Path("experiments/open_video/stage_b1_protocol.json")
STAGE_A2_MANIFEST = Path("results/open-video/stage-a2/input-manifest.json")
STAGE_A2_CORPUS = Path("results/open-video/stage-a2/corpus.json")
STAGE_B1_DIR = Path("results/open-video/stage-b1")


def validate_inputs(payload: Path, tokenizer, *, extra_entries: tuple[str, ...] = ()):
    """Fail-closed validation executed locally after prepare and on the GPU worker."""
    manifest = read_json(payload / "manifest.json")
    protocol = read_json(PROTOCOL)
    g1 = read_json(G1)
    probes = read_json(PROBES)
    verify_stage_a2_probes(probes, protocol)

    expected_entries = {"manifest.json", "stream.json", "heldout.json", "b0_baseline", *extra_entries}
    if {p.name for p in payload.iterdir()} != expected_entries:
        raise ValueError("Unexpected Stage B.1 payload entries")
    if manifest["experiment"] != protocol["experiment"] or manifest["protocol"] != protocol:
        raise ValueError("Unapproved Stage B.1 protocol")
    if not protocol.get("authorized"):
        raise ValueError("Stage B.1 protocol must be marked authorized")
    if manifest["foundation"] != g1["foundation"]:
        raise ValueError("Foundation differs from G1 protocol")

    expected_locks = {str(p): digest(p) for p in (G1, PROTOCOL, PROBES, MODEL_HASHES)}
    if manifest["protocol_files"] != expected_locks:
        raise ValueError("Frozen protocol, probe or model-hash checksum differs")
    for fname in ("stream.json", "heldout.json"):
        if digest(payload / fname) != manifest["payload_files"][fname]:
            raise ValueError(f"Payload file checksum differs: {fname}")

    # Verify all copied Stage A.2 B0 baseline checkpoints & reports.
    b0_dir = payload / "b0_baseline"
    for rel, expected_sha in manifest["b0_baseline_files"].items():
        fp = b0_dir / rel
        if not fp.is_file() or digest(fp) != expected_sha:
            raise ValueError(f"B0 baseline file missing or corrupted: {rel}")

    stream_data = read_json(payload / "stream.json")
    heldout = read_json(payload / "heldout.json")
    if digest(payload / "heldout.json") != manifest["expected_ami_heldout_sha256"]:
        raise ValueError("AMI held-out file checksum differs from frozen lock")

    context = manifest["model_context"]
    rows = stream_data["exposures"]
    expected_n = protocol["expected_exposures"]
    if len(rows) != expected_n:
        raise ValueError(f"Training stream exposure count mismatch: {len(rows)} vs {expected_n}")
    if [r["experience_id"] for r in rows] != manifest["stream"]["exposure_order"]:
        raise ValueError("Training stream exposure order differs from manifest")
    if len({r["experience_id"] for r in rows}) != expected_n:
        raise ValueError("Duplicate experience in Stage B.1 stream (replay prohibited)")

    examples = [r["example"] for r in rows]
    if json_digest(examples) != manifest["stream_tokens_sha256"]:
        raise ValueError("Training stream token sequence digest mismatch")
    if manifest["stream_tokens_sha256"] != manifest["stage_a2_baseline"]["stage_a2_arm_a_tokens_sha256"]:
        raise ValueError("Training stream diverged from frozen Stage A.2 Arm A (food_cooking)")

    for cp in protocol["checkpoints"]:
        actual_cp_tok = sum(ex["supervised_tokens"] for ex in examples[:cp])
        expected_cp_tok = protocol["stream"]["expected_supervised_tokens"][f"cp_{cp}"]
        if actual_cp_tok != expected_cp_tok:
            raise ValueError(f"Stream cp@{cp} supervised token mismatch: {actual_cp_tok} vs {expected_cp_tok}")
    max_seq = max(len(ex["input_ids"]) for ex in examples)
    if max_seq != protocol["stream"]["expected_supervised_tokens"]["max_sequence_tokens"]:
        raise ValueError(f"Stream max sequence tokens mismatch: {max_seq}")

    for row, meta in zip(rows, manifest["stream"]["exposures"], strict=True):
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
            raise ValueError(f"Stream exposure contract mismatch on {row['experience_id']}")

    food_ret = stream_data["food_retention_probes"]
    scitech_ret = stream_data["scitech_retention_probes"]
    for key, plist in (("food_retention_probes", food_ret), ("scitech_retention_probes", scitech_ret)):
        if len(plist) != len(manifest[key]):
            raise ValueError(f"{key} count mismatch")
        for probe, meta in zip(plist, manifest[key], strict=True):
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

    return manifest, examples, food_ret, scitech_ret, heldout, held_examples


def prepare(
    stage_a2_payload: Path,
    stage_a2_results: Path,
    model_dir: Path,
    output: Path,
    published: Path,
):
    from transformers import PreTrainedTokenizerFast

    protocol = read_json(PROTOCOL)
    g1 = read_json(G1)
    probes = read_json(PROBES)
    verify_stage_a2_probes(probes, protocol)

    sa2_manifest = read_json(STAGE_A2_MANIFEST)
    sa2_arms = read_json(stage_a2_payload / "arms.json")
    sa2_heldout_path = stage_a2_payload / "heldout.json"
    if digest(sa2_heldout_path) != read_json(HISTORICAL)["files"]["heldout.json"]:
        raise ValueError("Stage A.2 AMI heldout.json does not match historical lock")

    context = verify_metadata(model_dir)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(model_dir / "tokenizer.json"),
        bos_token="<bos>",
        eos_token="<eos>",
    )

    # Extract immutable Stage A.2 Arm A (food_cooking) stream and retention probes.
    arm_a_rows = sa2_arms["arms"]["A"]
    arm_a_examples = [r["example"] for r in arm_a_rows]
    stream_tokens_sha = json_digest(arm_a_examples)
    if stream_tokens_sha != sa2_manifest["arm_tokens_sha256"]["A"]:
        raise ValueError("Stage A.2 Arm A payload tokens_sha256 mismatch")

    food_ret = sa2_arms["food_retention_probes"]
    scitech_ret = sa2_arms["scitech_retention_probes"]
    heldout = read_json(sa2_heldout_path)
    held_examples = [encode_window(row["target_text"], tokenizer, context - 2, context) for row in heldout]

    if output.exists():
        shutil.rmtree(output)
    output.mkdir(mode=0o700, parents=True)

    # Copy verified Stage A.2 B0 baseline (arm-a-s42 & arm-a-s43 step-32 checkpoints + reports)
    # and pin exact NLL parity references for base, b0-s42-step-32, and b0-s43-step-32.
    b0_dir = output / "b0_baseline"
    b0_dir.mkdir(mode=0o700)
    b0_files = {}
    sa2_source_rev = (stage_a2_results / "source-revision").read_text().strip()
    sa2_template = read_json(stage_a2_results / "evaluation" / "template-check.json")
    sa2_base_eval = read_json(stage_a2_results / "evaluation" / "base.json")

    eval_nll_refs = {
        "base": {
            "stage_a2_state_id": "base",
            "food_32_nll_sums": [r["nll_sum"] for r in sa2_base_eval["food_retention_nll"]],
            "scitech_32_nll_sums": [r["nll_sum"] for r in sa2_base_eval["scitech_retention_nll"]],
            "ami_16_nll_sums": [r["nll_sum"] for r in sa2_base_eval["ami_heldout_nll"]],
        }
    }
    b0_ckpt_digests = {}
    for seed in protocol["seeds"]:
        sa2_rid = f"arm-a-s{seed}"
        src_rep = stage_a2_results / f"{sa2_rid}.json"
        dst_rep = b0_dir / f"{sa2_rid}.json"
        shutil.copy2(src_rep, dst_rep)
        b0_files[f"{sa2_rid}.json"] = digest(dst_rep)

        src_ckpt = stage_a2_results / sa2_rid / "step-32"
        dst_ckpt = b0_dir / sa2_rid / "step-32"
        shutil.copytree(src_ckpt, dst_ckpt)
        for fp in sorted(dst_ckpt.iterdir()):
            rel = f"{sa2_rid}/step-32/{fp.name}"
            b0_files[rel] = digest(fp)
        b0_ckpt_digests[sa2_rid] = digest(dst_ckpt / "manifest.json")

        sa2_eval = read_json(stage_a2_results / "evaluation" / f"{sa2_rid}-step-32.json")
        eval_nll_refs[f"b0-s{seed}-step-32"] = {
            "stage_a2_state_id": f"{sa2_rid}-step-32",
            "food_32_nll_sums": [r["nll_sum"] for r in sa2_eval["food_retention_nll"]],
            "scitech_32_nll_sums": [r["nll_sum"] for r in sa2_eval["scitech_retention_nll"]],
            "ami_16_nll_sums": [r["nll_sum"] for r in sa2_eval["ami_heldout_nll"]],
        }

    write_json(output / "stream.json", {
        "exposures": arm_a_rows,
        "food_retention_probes": food_ret,
        "scitech_retention_probes": scitech_ret,
    })
    shutil.copy2(sa2_heldout_path, output / "heldout.json")

    def strip_example(plist):
        return [{k: v for k, v in p.items() if k != "example"} for p in plist]

    manifest = {
        "experiment": protocol["experiment"],
        "protocol": protocol,
        "foundation": g1["foundation"],
        "model_context": context,
        "protocol_files": {str(p): digest(p) for p in (G1, PROTOCOL, PROBES, MODEL_HASHES)},
        "source_manifest_hashes": {
            str(STAGE_A2_MANIFEST): digest(STAGE_A2_MANIFEST),
            str(STAGE_A2_CORPUS): digest(STAGE_A2_CORPUS),
        },
        "expected_ami_heldout_sha256": read_json(HISTORICAL)["files"]["heldout.json"],
        "heldout_order": [row["experience_id"] for row in heldout],
        "heldout_tokens_sha256": json_digest(held_examples),
        "stage_a2_baseline": {
            "source_experiment": "gemma-open-video-stage-a2",
            "source_revision": sa2_source_rev,
            "stage_a2_manifest_sha256": digest(STAGE_A2_MANIFEST),
            "foundation_sha256": sa2_template["foundation_sha256"],
            "stage_a2_arm_a_tokens_sha256": sa2_manifest["arm_tokens_sha256"]["A"],
            "b0_checkpoint_step": 32,
            "b0_checkpoint_parent_step": 16,
            "b0_checkpoint_manifest_digests": b0_ckpt_digests,
            "eval_nll_refs": eval_nll_refs,
        },
        "b0_baseline_files": b0_files,
        "stream": sa2_manifest["arms"]["A"],
        "stream_tokens_sha256": stream_tokens_sha,
        "food_retention_probes": strip_example(food_ret),
        "scitech_retention_probes": strip_example(scitech_ret),
        "payload_files": {name: digest(output / name) for name in ("stream.json", "heldout.json")},
    }
    write_json(output / "manifest.json", manifest)

    # Local fail-closed verification.
    validate_inputs(output, tokenizer)

    if published:
        published.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output / "manifest.json", published)
    print(f"Prepared and verified Stage B.1 payload at {output}")
    print(f"Manifest SHA-256: {digest(output / 'manifest.json')}")
    print(f"Stream tokens_sha256: {stream_tokens_sha} (32 exposures, 21,584 supervised tokens, max_seq=2455)")
    print(f"Arms locked: {list(protocol['arms'])} | New runs: {len(protocol['train_order']) * len(protocol['seeds'])} | Reused B0+base: 3")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-a2-payload", type=Path, default=Path(".local/open-video/stage-a2-payload"))
    parser.add_argument("--stage-a2-results", type=Path, default=Path(".local/open-video/stage-a2-run/collected/results"))
    parser.add_argument("--model-dir", type=Path, default=Path(".local/gemma-g0-metadata"))
    parser.add_argument("--output", type=Path, default=Path(".local/open-video/stage-b1-payload"))
    parser.add_argument("--published", type=Path, default=Path("results/open-video/stage-b1/input-manifest.json"))
    args = parser.parse_args()
    prepare(args.stage_a2_payload, args.stage_a2_results, args.model_dir, args.output, args.published)


if __name__ == "__main__":
    main()
