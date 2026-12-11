"""Prepare and verify the immutable Stage A.1 open-video + matched control payload and manifest."""

import argparse
import hashlib
from pathlib import Path
import shutil

from experiments.gemma.e01.prepare import G1, HISTORICAL, MODEL_HASHES, encode_window, verify_metadata
from experiments.gemma.e02.build_matrix import assemble
from experiments.gemma.validate import json_digest, read_json
from experiments.open_video.stage_a_prepare import CORPUS as STAGE_A_CORPUS, PROBES, verify_probe_battery
from reelgpt.run import digest, write_json

PROTOCOL = Path("experiments/open_video/stage_a1_protocol.json")
STAGE_A_MANIFEST = Path("results/open-video/stage-a/input-manifest.json")
STAGE_A1_DIR = Path("results/open-video/stage-a1")
VIDEO_CORPUS = STAGE_A1_DIR / "video-corpus.json"
VIDEO_SELECTION = STAGE_A1_DIR / "video-selection.json"
CONTROL_CORPUS = STAGE_A1_DIR / "control-corpus.json"
CONTROL_AUDIT = STAGE_A1_DIR / "control-audit.json"
MATCHING_REPORT = STAGE_A1_DIR / "matching-report.json"


def segment_for(ordinal: int, checkpoints: list[int]) -> str:
    cp1, cp2 = checkpoints[0], checkpoints[1]
    if ordinal <= cp1:
        return f"prefix_1_{cp1}"
    if ordinal <= cp2:
        return f"mid_{cp1 + 1}_{cp2}"
    return f"late_{cp2 + 1}_{checkpoints[-1]}"


def build_video_retention_probes(video_corpus, workspace, tokenizer, context, stage_a_manifest):
    """Pin 1 retention probe per video exposure: exact Stage A probes for 1..19, first retained obs for 20..N."""
    checkpoints = video_corpus["checkpoints"]
    stage_a_ret_by_id = {p["experience_id"]: p for p in stage_a_manifest["retention_probes"]}
    probes = []
    for rec in video_corpus["records"]:
        ordinal = rec["exposure_index"]
        eid = rec["id"]
        obs_path = workspace / rec["private_observation_file"]
        if not obs_path.is_file():
            raise FileNotFoundError(f"Missing private video observation file: {obs_path}")
        if digest(obs_path) != rec["private_observation_file_sha256"]:
            raise ValueError(f"Private observation digest mismatch: {eid}")
        obs = read_json(obs_path)
        approved = obs["processed"]
        _, groups = assemble(approved["extraction"], approved["media"]["duration_s"], legacy_containment=False)
        seg = segment_for(ordinal, checkpoints)

        chosen = None
        fallback = None
        for channel in ("caption", "speech", "ocr"):
            for text, _ in groups[channel]:
                ids = tokenizer.encode(text, add_special_tokens=False)
                if not ids:
                    continue
                if len(ids) >= 8:
                    chosen = (channel, text, ids, False)
                    break
                if fallback is None and len(ids) >= 3:
                    fallback = (channel, text, ids, True)
            if chosen is not None:
                break
        if chosen is None:
            if fallback is None:
                # Fallback to concat representation if needed (e.g., short 2-token caption)
                text = (approved["representations"].get("concat") or "").strip()
                ids = tokenizer.encode(text, add_special_tokens=False)
                if len(ids) < 2:
                    raise ValueError(f"Could not construct retention probe for {eid}")
                chosen = ("concat", text, ids, True)
            else:
                chosen = fallback

        channel, text, ids, under_8 = chosen
        ex = encode_window(text, tokenizer, context - 2, context)
        prefix_tokens = max(1, min(2, len(ids) - 2)) if under_8 else min(16, len(ids) - 2)
        probe_id = f"vret-{ordinal:02d}-{eid}-{channel}"

        # Enforce exact mathematical equivalence on the immutable 19-item Stage A prefix!
        if ordinal <= 19:
            sa = stage_a_ret_by_id[eid]
            if json_digest(ex) != sa["tokens_sha256"] or prefix_tokens != sa["prefix_tokens"]:
                raise ValueError(f"Stage A prefix retention probe diverged on {eid}")

        probes.append({
            "probe_id": probe_id,
            "arm": "V",
            "experience_id": eid,
            "exposure_index": ordinal,
            "segment": seg,
            "channel": channel,
            "under_8_tokens": under_8,
            "observation_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "text_tokens": len(ids),
            "prefix_tokens": prefix_tokens,
            "sequence_tokens": len(ex["input_ids"]),
            "supervised_tokens": ex["supervised_tokens"],
            "tokens_sha256": json_digest(ex),
            "example": ex,
        })
    return probes


def build_control_retention_probes(control_corpus, private_control_reps, tokenizer, context):
    checkpoints = control_corpus["checkpoints"]
    by_id = {r["id"]: r for r in private_control_reps}
    probes = []
    for rec in control_corpus["records"]:
        ordinal = rec["exposure_index"]
        cid = rec["id"]
        text = by_id[cid]["text"]
        ids = tokenizer.encode(text, add_special_tokens=False)
        under_8 = len(ids) < 8
        prefix_tokens = max(1, min(2, len(ids) - 2)) if under_8 else min(16, len(ids) - 2)
        ex = encode_window(text, tokenizer, context - 2, context)
        probes.append({
            "probe_id": f"cret-{ordinal:02d}-{cid}",
            "arm": "T",
            "experience_id": cid,
            "exposure_index": ordinal,
            "segment": segment_for(ordinal, checkpoints),
            "channel": "control_prose",
            "under_8_tokens": under_8,
            "observation_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "text_tokens": len(ids),
            "prefix_tokens": prefix_tokens,
            "sequence_tokens": len(ex["input_ids"]),
            "supervised_tokens": ex["supervised_tokens"],
            "tokens_sha256": json_digest(ex),
            "example": ex,
        })
    return probes


def validate_inputs(payload: Path, tokenizer):
    """Fail-closed validation executed both locally after prepare and on the GPU worker."""
    manifest = read_json(payload / "manifest.json")
    protocol = read_json(PROTOCOL)
    g1 = read_json(G1)
    probes = read_json(PROBES)
    verify_probe_battery(probes, protocol)

    expected_entries = {"manifest.json", "arms.json", "heldout.json", "parent_checkpoints"}
    if {p.name for p in payload.iterdir()} != expected_entries:
        raise ValueError("Unexpected Stage A.1 payload entries")
    if manifest["experiment"] != protocol["experiment"] or manifest["protocol"] != protocol:
        raise ValueError("Unapproved Stage A.1 protocol")
    if manifest["foundation"] != g1["foundation"]:
        raise ValueError("Foundation differs from G1 protocol")

    expected_locks = {str(p): digest(p) for p in (G1, PROTOCOL, PROBES, MODEL_HASHES)}
    if manifest["protocol_files"] != expected_locks:
        raise ValueError("Frozen protocol, probe or model-hash checksum differs")
    for fname in ("arms.json", "heldout.json"):
        if digest(payload / fname) != manifest["payload_files"][fname]:
            raise ValueError(f"Payload file checksum differs: {fname}")

    # Verify all copied Stage A parent checkpoint files & reports.
    parent_dir = payload / "parent_checkpoints"
    for rel, expected_sha in manifest["parent_checkpoint_files"].items():
        fp = parent_dir / rel
        if not fp.is_file() or digest(fp) != expected_sha:
            raise ValueError(f"Parent checkpoint file missing or corrupted: {rel}")

    arms_data = read_json(payload / "arms.json")
    heldout = read_json(payload / "heldout.json")
    if digest(payload / "heldout.json") != manifest["expected_ami_heldout_sha256"]:
        raise ValueError("AMI held-out file checksum differs from frozen lock")

    context = manifest["model_context"]
    expected_n = protocol["expected_exposures"]
    if set(arms_data["arms"]) != {"V", "T"}:
        raise ValueError("Stage A.1 arm set must be {'V', 'T'}")

    encoded_arms = {}
    for arm in ("V", "T"):
        rows = arms_data["arms"][arm]
        if len(rows) != expected_n:
            raise ValueError(f"Arm {arm} exposure count mismatch: {len(rows)} vs {expected_n}")
        if [r["experience_id"] for r in rows] != manifest["arms"][arm]["exposure_order"]:
            raise ValueError(f"Arm {arm} exposure order differs from manifest")
        examples = [r["example"] for r in rows]
        if json_digest(examples) != manifest["arm_tokens_sha256"][arm]:
            raise ValueError(f"Arm {arm} token sequence digest mismatch")
        if arm == "V":
            # Verify immutable 19-exposure Stage A Arm A prefix!
            if json_digest(examples[:19]) != manifest["stage_a_parent"]["parent_arm_a_tokens_sha256"]:
                raise ValueError("Arm V prefix (1..19) token digest differs from frozen Stage A Arm A")
        for cp in protocol["checkpoints"]:
            actual_cp_tok = sum(ex["supervised_tokens"] for ex in examples[:cp])
            expected_cp_tok = protocol["expected_supervised_tokens"][arm][f"cp_{cp}"]
            if actual_cp_tok != expected_cp_tok:
                raise ValueError(f"Arm {arm} cp@{cp} supervised token mismatch: {actual_cp_tok} vs {expected_cp_tok}")
        max_seq = max(len(ex["input_ids"]) for ex in examples)
        if max_seq != protocol["expected_supervised_tokens"][arm]["max_sequence_tokens"]:
            raise ValueError(f"Arm {arm} max sequence tokens mismatch: {max_seq}")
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

    v_ret = arms_data["video_retention_probes"]
    c_ret = arms_data["control_retention_probes"]
    for key, plist in (("video_retention_probes", v_ret), ("control_retention_probes", c_ret)):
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

    return manifest, encoded_arms, v_ret, c_ret, heldout, held_examples


def prepare(workspace: Path, model_dir: Path, ami_heldout: Path, stage_a_merged: Path, output: Path, published: Path):
    from transformers import PreTrainedTokenizerFast

    protocol = read_json(PROTOCOL)
    g1 = read_json(G1)
    probes = read_json(PROBES)
    verify_probe_battery(probes, protocol)

    stage_a_corpus = read_json(STAGE_A_CORPUS)
    stage_a_manifest = read_json(STAGE_A_MANIFEST)
    video_corpus = read_json(VIDEO_CORPUS)
    control_corpus = read_json(CONTROL_CORPUS)

    v_reps_path = workspace / "stage-a1-video-representations.json"
    c_reps_path = workspace / "stage-a1-control-representations.json"
    if digest(v_reps_path) != video_corpus["private_video_representations_sha256"]:
        raise ValueError("Private Stage A.1 video representations digest mismatch")
    if digest(c_reps_path) != control_corpus["private_control_representations_sha256"]:
        raise ValueError("Private Stage A.1 control representations digest mismatch")
    if digest(ami_heldout) != read_json(HISTORICAL)["files"]["heldout.json"]:
        raise ValueError("Supplied AMI heldout.json does not match historical lock")

    context = verify_metadata(model_dir)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(model_dir / "tokenizer.json"),
        bos_token="<bos>",
        eos_token="<eos>",
    )

    v_reps_by_id = {r["id"]: r for r in read_json(v_reps_path)}
    c_reps_by_id = {r["id"]: r for r in read_json(c_reps_path)}

    # Verify immutable 19-exposure Stage A prefix order.
    if video_corpus["exposure_order"][:19] != stage_a_corpus["proposed_exposure_order"]:
        raise ValueError("Video corpus first 19 exposures differ from Stage A prefix")

    # Encode both arms.
    arms_payload = {}
    arms_manifest = {}
    arm_tokens_sha256 = {}

    for arm, corpus_doc, reps_by_id, text_key in (
        ("V", video_corpus, v_reps_by_id, "concat"),
        ("T", control_corpus, c_reps_by_id, "text"),
    ):
        rows = []
        meta_rows = []
        cum = 0
        for rec in corpus_doc["records"]:
            eid = rec["id"]
            text = reps_by_id[eid][text_key]
            expected_text_sha = rec["concat_sha256"] if arm == "V" else rec["text_sha256"]
            if hashlib.sha256(text.encode()).hexdigest() != expected_text_sha:
                raise ValueError(f"Arm {arm} text digest mismatch on {eid}")
            ex = encode_window(text, tokenizer, context - 2, context)
            if len(ex["input_ids"]) != rec["sequence_tokens"] or ex["supervised_tokens"] != rec["supervised_tokens"]:
                raise ValueError(f"Arm {arm} token count mismatch on {eid}")
            cum += ex["supervised_tokens"]
            rows.append({
                "exposure_index": rec["exposure_index"],
                "experience_id": eid,
                "text_sha256": expected_text_sha,
                "example": ex,
            })
            meta_rows.append({
                "exposure_index": rec["exposure_index"],
                "experience_id": eid,
                "text_sha256": expected_text_sha,
                "sequence_tokens": len(ex["input_ids"]),
                "supervised_tokens": ex["supervised_tokens"],
                "cumulative_supervised_tokens": cum,
                "tokens_sha256": json_digest(ex),
            })
        arms_payload[arm] = rows
        examples = [r["example"] for r in rows]
        arm_tokens_sha256[arm] = json_digest(examples)
        if arm == "V" and json_digest(examples[:19]) != stage_a_manifest["arm_tokens_sha256"]["A"]:
            raise ValueError("Arm V prefix tokens_sha256 differs from Stage A Arm A")
        arms_manifest[arm] = {
            "exposure_order": [r["experience_id"] for r in rows],
            "total_supervised_tokens": cum,
            "checkpoint_supervised_tokens": {
                str(cp): sum(m["supervised_tokens"] for m in meta_rows[:cp])
                for cp in protocol["checkpoints"]
            },
            "max_sequence_tokens": max(m["sequence_tokens"] for m in meta_rows),
            "exposures": meta_rows,
        }

    # Build retention probes for both Video and Control corpora + verify AMI heldout.
    v_retention = build_video_retention_probes(video_corpus, workspace, tokenizer, context, stage_a_manifest)
    c_retention = build_control_retention_probes(control_corpus, read_json(c_reps_path), tokenizer, context)
    heldout = read_json(ami_heldout)
    held_examples = [encode_window(row["target_text"], tokenizer, context - 2, context) for row in heldout]

    # Prepare output payload directory and copy Stage A parent step-19 checkpoints + reports.
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(mode=0o700, parents=True)

    parent_dir = output / "parent_checkpoints"
    parent_dir.mkdir(mode=0o700)
    parent_checkpoint_files = {}
    parent_source_rev = (stage_a_merged / "source-revision").read_text().strip()
    parent_template = read_json(stage_a_merged / "evaluation" / "template-check.json")
    parent_base_eval = read_json(stage_a_merged / "evaluation" / "base.json")

    parent_eval_refs = {
        "base": {
            "retention_19_nll_sums": [r["nll_sum"] for r in parent_base_eval["retention_nll"]],
            "ami_16_nll_sums": [r["nll_sum"] for r in parent_base_eval["ami_heldout_nll"]],
        }
    }
    parent_ckpt_manifest_digests = {}
    for seed in protocol["seeds"]:
        sa_run_id = f"arm-a-s{seed}"
        src_report = stage_a_merged / f"{sa_run_id}.json"
        dst_report = parent_dir / f"{sa_run_id}.json"
        shutil.copy2(src_report, dst_report)
        parent_checkpoint_files[f"{sa_run_id}.json"] = digest(dst_report)

        src_ckpt = stage_a_merged / sa_run_id / "step-19"
        dst_ckpt = parent_dir / sa_run_id / "step-19"
        shutil.copytree(src_ckpt, dst_ckpt)
        for fp in sorted(dst_ckpt.iterdir()):
            rel = f"{sa_run_id}/step-19/{fp.name}"
            parent_checkpoint_files[rel] = digest(fp)
        parent_ckpt_manifest_digests[sa_run_id] = digest(dst_ckpt / "manifest.json")

        sa_eval = read_json(stage_a_merged / "evaluation" / f"{sa_run_id}-step-19.json")
        parent_eval_refs[f"arm-v-s{seed}-step-19"] = {
            "stage_a_state_id": f"{sa_run_id}-step-19",
            "retention_19_nll_sums": [r["nll_sum"] for r in sa_eval["retention_nll"]],
            "ami_16_nll_sums": [r["nll_sum"] for r in sa_eval["ami_heldout_nll"]],
        }

    write_json(output / "arms.json", {
        "arms": arms_payload,
        "video_retention_probes": v_retention,
        "control_retention_probes": c_retention,
    })
    shutil.copy2(ami_heldout, output / "heldout.json")

    def strip_example(plist):
        return [{k: v for k, v in p.items() if k != "example"} for p in plist]

    manifest = {
        "experiment": protocol["experiment"],
        "protocol": protocol,
        "foundation": g1["foundation"],
        "model_context": context,
        "protocol_files": {str(p): digest(p) for p in (G1, PROTOCOL, PROBES, MODEL_HASHES)},
        "source_manifest_hashes": {
            str(p): digest(p)
            for p in (STAGE_A_CORPUS, STAGE_A_MANIFEST, VIDEO_CORPUS, VIDEO_SELECTION, CONTROL_CORPUS, CONTROL_AUDIT, MATCHING_REPORT)
        },
        "private_video_representations_sha256": video_corpus["private_video_representations_sha256"],
        "private_control_representations_sha256": control_corpus["private_control_representations_sha256"],
        "expected_ami_heldout_sha256": read_json(HISTORICAL)["files"]["heldout.json"],
        "heldout_order": [row["experience_id"] for row in heldout],
        "heldout_tokens_sha256": json_digest(held_examples),
        "stage_a_parent": {
            "parent_experiment": "gemma-open-video-stage-a",
            "parent_source_revision": parent_source_rev,
            "parent_manifest_sha256": digest(STAGE_A_MANIFEST),
            "parent_foundation_sha256": parent_template["foundation_sha256"],
            "parent_arm_a_tokens_sha256": stage_a_manifest["arm_tokens_sha256"]["A"],
            "parent_checkpoint_step": 19,
            "parent_checkpoint_parent_step": 9,
            "parent_checkpoint_manifest_digests": parent_ckpt_manifest_digests,
            "parent_eval_nll_refs": parent_eval_refs,
        },
        "parent_checkpoint_files": parent_checkpoint_files,
        "arms": arms_manifest,
        "arm_tokens_sha256": arm_tokens_sha256,
        "video_retention_probes": strip_example(v_retention),
        "control_retention_probes": strip_example(c_retention),
        "payload_files": {name: digest(output / name) for name in ("arms.json", "heldout.json")},
    }
    write_json(output / "manifest.json", manifest)

    # Local fail-closed verification.
    validate_inputs(output, tokenizer)

    if published:
        published.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output / "manifest.json", published)
    print(f"Prepared and verified Stage A.1 payload at {output}")
    print(f"Manifest SHA-256: {digest(output / 'manifest.json')}")
    print(
        f"Arm V tokens: {arms_manifest['V']['checkpoint_supervised_tokens']} (max_seq={arms_manifest['V']['max_sequence_tokens']}) | "
        f"Arm T tokens: {arms_manifest['T']['checkpoint_supervised_tokens']} (max_seq={arms_manifest['T']['max_sequence_tokens']})"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path(".local/open-video"))
    parser.add_argument("--model-dir", type=Path, default=Path(".local/gemma-g0-metadata"))
    parser.add_argument("--ami-heldout", type=Path, default=Path(".local/open-video/stage-a-payload/heldout.json"))
    parser.add_argument("--stage-a-merged", type=Path, default=Path(".local/open-video/stage-a-merged"))
    parser.add_argument("--output", type=Path, default=Path(".local/open-video/stage-a1-payload"))
    parser.add_argument("--published", type=Path, default=Path("results/open-video/stage-a1/input-manifest.json"))
    args = parser.parse_args()
    prepare(args.workspace, args.model_dir, args.ami_heldout, args.stage_a_merged, args.output, args.published)


if __name__ == "__main__":
    main()
