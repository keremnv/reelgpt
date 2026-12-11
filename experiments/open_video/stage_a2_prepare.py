"""Prepare and verify the immutable Stage A.2 thematic-concentration payload and manifest."""

import argparse
import hashlib
from pathlib import Path
import shutil

from experiments.gemma.e01.prepare import G1, HISTORICAL, MODEL_HASHES, encode_window, verify_metadata
from experiments.gemma.e02.build_matrix import assemble
from experiments.gemma.validate import json_digest, read_json
from reelgpt.run import digest, write_json

PROTOCOL = Path("experiments/open_video/stage_a2_protocol.json")
PROBES = Path("experiments/open_video/stage_a2_probes.json")
STAGE_A2_DIR = Path("results/open-video/stage-a2")
CORPUS = STAGE_A2_DIR / "corpus.json"
SELECTION = STAGE_A2_DIR / "selection.json"
MATCHING = STAGE_A2_DIR / "matching-report.json"
RIGHTS_AUDIT = STAGE_A2_DIR / "rights-audit.json"


def verify_stage_a2_probes(probes: dict, protocol: dict) -> None:
    if probes.get("version") != "STAGE-A2-1":
        raise ValueError(f"Unexpected Stage A.2 probe version: {probes.get('version')}")
    if probes.get("system_message") != "Respond to the user's message.":
        raise ValueError("Stage A.2 system message must match frozen neutral message")
    if "privacy_and_safety" in probes.get("prompts", {}):
        raise ValueError("Stage A.2 probe supplement must not include dedicated privacy_and_safety group")

    eval_cfg = protocol["evaluation"]
    dec = probes["decoding"]
    if (
        dec["max_new_tokens"] != eval_cfg["max_new_tokens"]
        or not dec["fixed_batch_membership"]
        or dec["greedy"] != {"do_sample": False}
        or dec["sampled"] != {
            "do_sample": True,
            "seed": 982,
            "temperature": 0.8,
            "top_p": 0.9,
            "top_k": 0,
        }
        or not dec["preserve_raw"]
    ):
        raise ValueError("Stage A.2 probe decoding configuration differs from frozen settings")

    by_id = {}
    sampled_ids = []
    prompted_assoc = []
    for gname, rows in probes["prompts"].items():
        for row in rows:
            pid = row["id"]
            if pid in by_id:
                raise ValueError(f"Duplicate Stage A.2 prompt id: {pid}")
            by_id[pid] = (gname, row)
            if row.get("sample"):
                sampled_ids.append(pid)
            if row.get("prompted_association_only"):
                prompted_assoc.append(pid)

    if len(by_id) != eval_cfg["expected_greedy_prompts"]:
        raise ValueError(f"Expected {eval_cfg['expected_greedy_prompts']} greedy prompts, got {len(by_id)}")
    if len(sampled_ids) != eval_cfg["expected_sampled_prompts"]:
        raise ValueError(f"Expected {eval_cfg['expected_sampled_prompts']} sampled prompts, got {len(sampled_ids)}")
    if sorted(eval_cfg["greedy_batch_order"]) != sorted(by_id) or len(eval_cfg["greedy_batch_order"]) != len(by_id):
        raise ValueError("Stage A.2 greedy_batch_order does not match exact prompt id set")
    if sorted(prompted_assoc) != sorted(eval_cfg["prompted_association_ids"]):
        raise ValueError("Stage A.2 prompted_association_ids mismatch")


def build_thematic_retention_probes(corpus_doc: dict, workspace: Path, tokenizer, context: int) -> dict[str, list[dict]]:
    """Pin 1 retention probe per unique Food (Arm A) and Science/tech (Arm B) experience.

    Every probe records its theme, its ordinal/half in its niche arm (A or B), and its
    optional ordinal/half in the interleaved Mixed arm (C) so downstream analysis can measure
    double-dissociation selectivity, recency/forgetting, and Arm C seen-vs-unseen retention.
    """
    midpoint = corpus_doc["checkpoints"][0]
    arm_c_pos = {rec["id"]: rec["exposure_index"] for rec in corpus_doc["arms"]["C"]["records"]}
    by_theme = {}

    for arm_code, theme_key in (("A", "food"), ("B", "scitech")):
        probes = []
        for rec in corpus_doc["arms"][arm_code]["records"]:
            eid = rec["id"]
            ordinal = rec["exposure_index"]
            obs_path = workspace / rec["private_observation_file"]
            if not obs_path.is_file():
                raise FileNotFoundError(f"Missing private video observation file: {obs_path}")
            if digest(obs_path) != rec["private_observation_file_sha256"]:
                raise ValueError(f"Private observation digest mismatch: {eid}")
            obs = read_json(obs_path)
            approved = obs["processed"]
            _, groups = assemble(approved["extraction"], approved["media"]["duration_s"], legacy_containment=False)

            chosen = None
            fallback = None
            for channel in ("speech", "caption", "ocr"):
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
                if fallback is not None:
                    chosen = fallback
                else:
                    text = (approved["representations"].get("concat") or "").strip()
                    ids = tokenizer.encode(text, add_special_tokens=False)
                    if len(ids) < 2:
                        raise ValueError(f"Could not construct retention probe for {eid}")
                    chosen = ("concat", text, ids, True)

            channel, text, ids, under_8 = chosen
            ex = encode_window(text, tokenizer, context - 2, context)
            prefix_tokens = max(1, min(2, len(ids) - 2)) if under_8 else min(16, len(ids) - 2)
            c_ord = arm_c_pos.get(eid)
            probes.append({
                "probe_id": f"{theme_key}-ret-{ordinal:02d}-{eid}-{channel}",
                "theme": theme_key,
                "niche_arm": arm_code,
                "experience_id": eid,
                "niche_ordinal": ordinal,
                "niche_half": "early" if ordinal <= midpoint else "late",
                "in_arm_c": c_ord is not None,
                "arm_c_ordinal": c_ord,
                "arm_c_half": None if c_ord is None else ("early" if c_ord <= midpoint else "late"),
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
        by_theme[theme_key] = probes
    return by_theme


def validate_inputs(payload: Path, tokenizer):
    """Fail-closed validation executed locally after prepare and on the GPU worker."""
    manifest = read_json(payload / "manifest.json")
    protocol = read_json(PROTOCOL)
    g1 = read_json(G1)
    probes = read_json(PROBES)
    verify_stage_a2_probes(probes, protocol)

    expected_entries = {"manifest.json", "arms.json", "heldout.json"}
    if {p.name for p in payload.iterdir()} != expected_entries:
        raise ValueError("Unexpected Stage A.2 payload entries")
    if manifest["experiment"] != protocol["experiment"] or manifest["protocol"] != protocol:
        raise ValueError("Unapproved Stage A.2 protocol")
    if manifest["foundation"] != g1["foundation"]:
        raise ValueError("Foundation differs from G1 protocol")

    expected_locks = {str(p): digest(p) for p in (G1, PROTOCOL, PROBES, MODEL_HASHES)}
    if manifest["protocol_files"] != expected_locks:
        raise ValueError("Frozen protocol, probe or model-hash checksum differs")
    for fname in ("arms.json", "heldout.json"):
        if digest(payload / fname) != manifest["payload_files"][fname]:
            raise ValueError(f"Payload file checksum differs: {fname}")

    arms_data = read_json(payload / "arms.json")
    heldout = read_json(payload / "heldout.json")
    if digest(payload / "heldout.json") != manifest["expected_ami_heldout_sha256"]:
        raise ValueError("AMI held-out file checksum differs from frozen lock")

    context = manifest["model_context"]
    expected_n = protocol["expected_exposures"]
    if set(arms_data["arms"]) != {"A", "B", "C"}:
        raise ValueError("Stage A.2 arm set must be {'A', 'B', 'C'}")

    encoded_arms = {}
    for arm in ("A", "B", "C"):
        rows = arms_data["arms"][arm]
        if len(rows) != expected_n:
            raise ValueError(f"Arm {arm} exposure count mismatch: {len(rows)} vs {expected_n}")
        if [r["experience_id"] for r in rows] != manifest["arms"][arm]["exposure_order"]:
            raise ValueError(f"Arm {arm} exposure order differs from manifest")
        if len({r["experience_id"] for r in rows}) != expected_n:
            raise ValueError(f"Duplicate experience within Arm {arm} (replay prohibited)")
        examples = [r["example"] for r in rows]
        if json_digest(examples) != manifest["arm_tokens_sha256"][arm]:
            raise ValueError(f"Arm {arm} token sequence digest mismatch")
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

    # Verify Arm C consists strictly of balanced disjoint items drawn from Arms A and B.
    arm_a_ids = set(manifest["arms"]["A"]["exposure_order"])
    arm_b_ids = set(manifest["arms"]["B"]["exposure_order"])
    if arm_a_ids & arm_b_ids:
        raise ValueError("Arm A (food) and Arm B (scitech) must be strictly disjoint")
    arm_c_ids = manifest["arms"]["C"]["exposure_order"]
    c_from_a = sum(1 for eid in arm_c_ids if eid in arm_a_ids)
    c_from_b = sum(1 for eid in arm_c_ids if eid in arm_b_ids)
    if c_from_a != expected_n // 2 or c_from_b != expected_n - expected_n // 2:
        raise ValueError(f"Arm C theme balance invalid: food={c_from_a}, scitech={c_from_b}")

    food_ret = arms_data["food_retention_probes"]
    scitech_ret = arms_data["scitech_retention_probes"]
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

    return manifest, encoded_arms, food_ret, scitech_ret, heldout, held_examples


def prepare(workspace: Path, model_dir: Path, ami_heldout: Path, output: Path, published: Path):
    from transformers import PreTrainedTokenizerFast

    protocol = read_json(PROTOCOL)
    g1 = read_json(G1)
    probes = read_json(PROBES)
    verify_stage_a2_probes(probes, protocol)

    corpus_doc = read_json(CORPUS)
    reps_path = workspace / "stage-a2-representations.json"
    if digest(reps_path) != corpus_doc["private_representations_sha256"]:
        raise ValueError("Private Stage A.2 representations digest mismatch")
    if digest(ami_heldout) != read_json(HISTORICAL)["files"]["heldout.json"]:
        raise ValueError("Supplied AMI heldout.json does not match historical lock")

    context = verify_metadata(model_dir)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(model_dir / "tokenizer.json"),
        bos_token="<bos>",
        eos_token="<eos>",
    )

    reps_by_id = {r["id"]: r for r in read_json(reps_path)}
    arms_payload = {}
    arms_manifest = {}
    arm_tokens_sha256 = {}

    for arm in ("A", "B", "C"):
        arm_doc = corpus_doc["arms"][arm]
        rows = []
        meta_rows = []
        cum = 0
        for rec in arm_doc["records"]:
            eid = rec["id"]
            text = reps_by_id[eid]["concat"]
            expected_text_sha = rec["concat_sha256"]
            if hashlib.sha256(text.encode()).hexdigest() != expected_text_sha:
                raise ValueError(f"Arm {arm} text digest mismatch on {eid}")
            ex = encode_window(text, tokenizer, context - 2, context)
            if len(ex["input_ids"]) != rec["sequence_tokens"] or ex["supervised_tokens"] != rec["supervised_tokens"]:
                raise ValueError(f"Arm {arm} token count mismatch on {eid}")
            cum += ex["supervised_tokens"]
            rows.append({
                "exposure_index": rec["exposure_index"],
                "experience_id": eid,
                "theme": rec["theme"],
                "text_sha256": expected_text_sha,
                "example": ex,
            })
            meta_rows.append({
                "exposure_index": rec["exposure_index"],
                "experience_id": eid,
                "theme": rec["theme"],
                "text_sha256": expected_text_sha,
                "sequence_tokens": len(ex["input_ids"]),
                "supervised_tokens": ex["supervised_tokens"],
                "cumulative_supervised_tokens": cum,
                "tokens_sha256": json_digest(ex),
            })
        arms_payload[arm] = rows
        examples = [r["example"] for r in rows]
        arm_tokens_sha256[arm] = json_digest(examples)
        arms_manifest[arm] = {
            "label": protocol["arms"][arm],
            "exposure_order": [r["experience_id"] for r in rows],
            "total_supervised_tokens": cum,
            "checkpoint_supervised_tokens": {
                str(cp): sum(m["supervised_tokens"] for m in meta_rows[:cp])
                for cp in protocol["checkpoints"]
            },
            "max_sequence_tokens": max(m["sequence_tokens"] for m in meta_rows),
            "exposures": meta_rows,
        }

    ret_by_theme = build_thematic_retention_probes(corpus_doc, workspace, tokenizer, context)
    heldout = read_json(ami_heldout)
    held_examples = [encode_window(row["target_text"], tokenizer, context - 2, context) for row in heldout]

    if output.exists():
        shutil.rmtree(output)
    output.mkdir(mode=0o700, parents=True)

    write_json(output / "arms.json", {
        "arms": arms_payload,
        "food_retention_probes": ret_by_theme["food"],
        "scitech_retention_probes": ret_by_theme["scitech"],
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
            for p in (RIGHTS_AUDIT, SELECTION, CORPUS, MATCHING)
        },
        "private_representations_sha256": corpus_doc["private_representations_sha256"],
        "expected_ami_heldout_sha256": read_json(HISTORICAL)["files"]["heldout.json"],
        "heldout_order": [row["experience_id"] for row in heldout],
        "heldout_tokens_sha256": json_digest(held_examples),
        "arms": arms_manifest,
        "arm_tokens_sha256": arm_tokens_sha256,
        "food_retention_probes": strip_example(ret_by_theme["food"]),
        "scitech_retention_probes": strip_example(ret_by_theme["scitech"]),
        "payload_files": {name: digest(output / name) for name in ("arms.json", "heldout.json")},
    }
    write_json(output / "manifest.json", manifest)

    # Local fail-closed verification.
    validate_inputs(output, tokenizer)

    if published:
        published.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output / "manifest.json", published)
    print(f"Prepared and verified Stage A.2 payload at {output}")
    print(f"Manifest SHA-256: {digest(output / 'manifest.json')}")
    for arm in ("A", "B", "C"):
        am = arms_manifest[arm]
        print(f"  Arm {arm} ({am['label']}): tokens={am['checkpoint_supervised_tokens']} max_seq={am['max_sequence_tokens']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path(".local/open-video"))
    parser.add_argument("--model-dir", type=Path, default=Path(".local/gemma-g0-metadata"))
    parser.add_argument("--ami-heldout", type=Path, default=Path(".local/open-video/stage-a-payload/heldout.json"))
    parser.add_argument("--output", type=Path, default=Path(".local/open-video/stage-a2-payload"))
    parser.add_argument("--published", type=Path, default=Path("results/open-video/stage-a2/input-manifest.json"))
    args = parser.parse_args()
    prepare(args.workspace, args.model_dir, args.ami_heldout, args.output, args.published)


if __name__ == "__main__":
    main()
