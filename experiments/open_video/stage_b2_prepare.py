"""Prepare and verify immutable per-worker Stage B.2 payloads and published input manifest."""

import argparse
import hashlib
from pathlib import Path
import shutil

from experiments.gemma.e01.prepare import G1, HISTORICAL, MODEL_HASHES, encode_window, verify_metadata
from experiments.gemma.e02.build_matrix import assemble
from experiments.gemma.validate import json_digest, read_json
from experiments.open_video.stage_a2_prepare import PROBES, verify_stage_a2_probes
from reelgpt.run import digest, write_json

PROTOCOL = Path("experiments/open_video/stage_b2_protocol.json")
MT_PROBES = Path("experiments/open_video/stage_b2_multiturn_probes.json")
STAGE_A2_MANIFEST = Path("results/open-video/stage-a2/input-manifest.json")
STAGE_B1_MANIFEST = Path("results/open-video/stage-b1/input-manifest.json")
STAGE_B2_DIR = Path("results/open-video/stage-b2")
CORPUS = STAGE_B2_DIR / "corpus.json"
SELECTION = STAGE_B2_DIR / "selection.json"
MATCHING = STAGE_B2_DIR / "matching-report.json"
RIGHTS_AUDIT = STAGE_B2_DIR / "rights-audit.json"
EXTRACTION = STAGE_B2_DIR / "extraction-report.json"

PARENT_SOURCES = {
    "food-b0-s42": ("stage_a2", "arm-a-s42"),
    "food-b0-s43": ("stage_a2", "arm-a-s43"),
    "scitech-b0-s42": ("stage_a2", "arm-b-s42"),
    "scitech-b0-s43": ("stage_a2", "arm-b-s43"),
    "food-b5a-s42": ("stage_b1", "b5a-s42"),
    "food-b5a-s43": ("stage_b1", "b5a-s43"),
    "food-b5b-s42": ("stage_b1", "b5b-s42"),
    "food-b5b-s43": ("stage_b1", "b5b-s43"),
}


def verify_stage_b2_multiturn_probes(mt_probes: dict, protocol: dict) -> None:
    mt_cfg = protocol["evaluation"]["multiturn"]
    if mt_probes.get("version") != mt_cfg["version"]:
        raise ValueError(f"Unexpected multi-turn probe version: {mt_probes.get('version')}")
    if mt_probes.get("status") != "authorized":
        raise ValueError(f"Multi-turn probe battery must be marked authorized, got {mt_probes.get('status')}")
    if mt_probes.get("system_message") != "Respond to the user's message.":
        raise ValueError("Multi-turn system message must match frozen neutral message")

    rules = mt_probes["session_rules"]
    if (
        not rules["isolated_sessions"]
        or not rules["preserve_history_within_session"]
        or rules["external_memory_or_retrieval"]
        or rules["turns_per_session"] != mt_cfg["turns_per_session"]
        or not rules["model_own_replies_fed_forward"]
        or not rules["never_train_on_prompts_or_outputs"]
    ):
        raise ValueError("Multi-turn session rules differ from frozen protocol")

    dec = mt_probes["decoding"]
    if (
        dec["attention"] != protocol["evaluation"]["attention"]
        or dec["max_new_tokens_per_turn"] != mt_cfg["max_new_tokens_per_turn"]
        or not dec["fixed_batch_membership"]
        or dec["greedy_batch_size"] != mt_cfg["greedy_batch_size"]
        or dec["sampled_batch_size"] != mt_cfg["sampled_batch_size"]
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
        raise ValueError("Multi-turn decoding configuration differs from frozen protocol")

    by_id = {}
    sampled_ids = []
    prompted_assoc = []
    for family, rows in mt_probes["sessions"].items():
        for row in rows:
            sid = row["id"]
            if sid in by_id:
                raise ValueError(f"Duplicate multi-turn session id: {sid}")
            if len(row["turns"]) != mt_cfg["turns_per_session"]:
                raise ValueError(f"Session {sid} turn count mismatch: {len(row['turns'])}")
            by_id[sid] = (family, row)
            if row.get("sample"):
                sampled_ids.append(sid)
            if row.get("prompted_association_only"):
                prompted_assoc.append(sid)

    if len(by_id) != mt_cfg["expected_sessions"]:
        raise ValueError(f"Expected {mt_cfg['expected_sessions']} multi-turn sessions, got {len(by_id)}")
    if len(sampled_ids) != mt_cfg["expected_sampled_sessions"]:
        raise ValueError(f"Expected {mt_cfg['expected_sampled_sessions']} sampled multi-turn sessions, got {len(sampled_ids)}")
    if sorted(mt_cfg["session_order"]) != sorted(by_id) or len(mt_cfg["session_order"]) != len(by_id):
        raise ValueError("Multi-turn session_order does not match exact session id set")
    if sorted(prompted_assoc) != sorted(mt_cfg["prompted_association_ids"]):
        raise ValueError("Multi-turn prompted_association_ids mismatch")


def build_stage_b2_retention_probes(
    corpus_doc: dict,
    sa2_arms: dict,
    workspace: Path,
    tokenizer,
    context: int,
) -> dict[str, list[dict]]:
    """Preserve Stage A.2's exact 1..32 retention probes verbatim and append 33..64 probes identically."""
    by_theme = {}
    for theme_key, sa2_key, niche_arm in (
        ("food", "food_retention_probes", "A"),
        ("scitech", "scitech_retention_probes", "B"),
    ):
        records = corpus_doc["themes"][theme_key]["records"]
        prefix_probes = []
        for rec, p in zip(records[:32], sa2_arms[sa2_key], strict=True):
            if p["experience_id"] != rec["id"] or p["niche_ordinal"] != rec["exposure_index"]:
                raise ValueError(f"Prefix retention probe mismatch on {theme_key} ordinal {rec['exposure_index']}")
            prefix_probes.append({
                **p,
                "segment": "prefix_1_32",
                "append_half": None,
            })

        append_probes = []
        for rec in records[32:]:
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
            append_probes.append({
                "probe_id": f"{theme_key}-ret-{ordinal:02d}-{eid}-{channel}",
                "theme": theme_key,
                "niche_arm": niche_arm,
                "experience_id": eid,
                "niche_ordinal": ordinal,
                "niche_half": "append_early" if ordinal <= 48 else "append_late",
                "segment": "append_33_64",
                "append_half": "early_append" if ordinal <= 48 else "late_append",
                "in_arm_c": False,
                "arm_c_ordinal": None,
                "arm_c_half": None,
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

        by_theme[theme_key] = prefix_probes + append_probes
    return by_theme


def validate_inputs(payload: Path, tokenizer, *, extra_entries: tuple[str, ...] = ()):
    """Fail-closed validation executed locally after prepare and on every GPU worker."""
    manifest = read_json(payload / "manifest.json")
    protocol = read_json(PROTOCOL)
    g1 = read_json(G1)
    probes = read_json(PROBES)
    mt_probes = read_json(MT_PROBES)
    verify_stage_a2_probes(probes, protocol)
    verify_stage_b2_multiturn_probes(mt_probes, protocol)

    expected_entries = {"manifest.json", "streams.json", "heldout.json", "parent_checkpoints", *extra_entries}
    if {p.name for p in payload.iterdir()} != expected_entries:
        raise ValueError(f"Unexpected Stage B.2 payload entries: {sorted(p.name for p in payload.iterdir())}")
    if manifest["experiment"] != protocol["experiment"] or manifest["protocol"] != protocol:
        raise ValueError("Unapproved Stage B.2 protocol")
    if not protocol.get("authorized"):
        raise ValueError("Stage B.2 protocol must be marked authorized")
    if manifest["foundation"] != g1["foundation"]:
        raise ValueError("Foundation differs from G1 protocol")

    worker_id = manifest["worker_id"]
    if worker_id not in protocol["workers"]:
        raise ValueError(f"Unknown Stage B.2 worker_id: {worker_id}")
    worker_plan = protocol["workers"][worker_id]
    if manifest["worker_plan"] != worker_plan:
        raise ValueError(f"Worker plan differs from frozen protocol for {worker_id}")

    expected_locks = {str(p): digest(p) for p in (G1, PROTOCOL, PROBES, MT_PROBES, MODEL_HASHES)}
    if manifest["protocol_files"] != expected_locks:
        raise ValueError("Frozen protocol, probe, multi-turn probe, or model-hash checksum differs")
    for fname in ("streams.json", "heldout.json"):
        if digest(payload / fname) != manifest["payload_files"][fname]:
            raise ValueError(f"Payload file checksum differs: {fname}")

    parent_dir = payload / "parent_checkpoints"
    if not parent_dir.is_dir():
        raise ValueError("Missing parent_checkpoints directory")
    expected_parents = {r["run_id"] for r in worker_plan["runs"] if r["start_mode"] == "continue"}
    if set(manifest["parent_checkpoints"]) != expected_parents:
        raise ValueError(f"Parent checkpoint set mismatch for {worker_id}")
    for rel, expected_sha in manifest["parent_checkpoint_files"].items():
        fp = parent_dir / rel
        if not fp.is_file() or digest(fp) != expected_sha:
            raise ValueError(f"Parent checkpoint file missing or corrupted: {rel}")

    streams_data = read_json(payload / "streams.json")
    heldout = read_json(payload / "heldout.json")
    if digest(payload / "heldout.json") != manifest["expected_ami_heldout_sha256"]:
        raise ValueError("AMI held-out file checksum differs from frozen lock")

    context = manifest["model_context"]
    expected_n = protocol["expected_exposures"]
    prefix_n = protocol["prefix_exposures"]
    if set(streams_data["streams"]) != {"food", "scitech"}:
        raise ValueError("Stage B.2 stream set must be {'food', 'scitech'}")

    encoded_streams = {}
    for theme in ("food", "scitech"):
        rows = streams_data["streams"][theme]
        stream_meta = manifest["streams"][theme]
        proto_stream = protocol["streams"][theme]
        if len(rows) != expected_n:
            raise ValueError(f"Stream {theme} exposure count mismatch: {len(rows)} vs {expected_n}")
        if [r["experience_id"] for r in rows] != stream_meta["exposure_order"]:
            raise ValueError(f"Stream {theme} exposure order differs from manifest")
        if len({r["experience_id"] for r in rows}) != expected_n:
            raise ValueError(f"Duplicate experience in stream {theme} (replay prohibited)")

        examples = [r["example"] for r in rows]
        if json_digest(examples[:prefix_n]) != proto_stream["prefix_tokens_sha256"]:
            raise ValueError(f"Stream {theme} prefix 1..{prefix_n} token digest diverged from Stage A.2 lock")
        if json_digest(examples) != proto_stream["stream_tokens_sha256"]:
            raise ValueError(f"Stream {theme} full 1..{expected_n} token digest diverged from Stage B.2 lock")
        if manifest["stream_tokens_sha256"][theme] != proto_stream["stream_tokens_sha256"]:
            raise ValueError(f"Manifest stream_tokens_sha256 mismatch for {theme}")

        for cp in protocol["checkpoints"]:
            actual_cp_tok = sum(ex["supervised_tokens"] for ex in examples[:cp])
            expected_cp_tok = proto_stream["expected_supervised_tokens"][f"cp_{cp}"]
            if actual_cp_tok != expected_cp_tok:
                raise ValueError(f"Stream {theme} cp@{cp} token mismatch: {actual_cp_tok} vs {expected_cp_tok}")
        max_seq = max(len(ex["input_ids"]) for ex in examples)
        if max_seq != proto_stream["expected_supervised_tokens"]["max_sequence_tokens"]:
            raise ValueError(f"Stream {theme} max sequence mismatch: {max_seq}")

        for row, meta in zip(rows, stream_meta["exposures"], strict=True):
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
                raise ValueError(f"Stream {theme} exposure contract mismatch on {row['experience_id']}")
        encoded_streams[theme] = examples

    if set(manifest["streams"]["food"]["exposure_order"]) & set(manifest["streams"]["scitech"]["exposure_order"]):
        raise ValueError("Food and Sci/Tech streams must be strictly disjoint")

    food_ret = streams_data["food_retention_probes"]
    scitech_ret = streams_data["scitech_retention_probes"]
    for key, plist in (("food_retention_probes", food_ret), ("scitech_retention_probes", scitech_ret)):
        if len(plist) != expected_n or len(plist) != len(manifest[key]):
            raise ValueError(f"{key} count mismatch: {len(plist)}")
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

    return manifest, encoded_streams, food_ret, scitech_ret, heldout, held_examples


def _extract_nll_ref(eval_json: Path, source_state_id: str) -> dict:
    doc = read_json(eval_json)
    return {
        "source_state_id": source_state_id,
        "food_32_nll_sums": [r["nll_sum"] for r in doc["food_retention_nll"]],
        "scitech_32_nll_sums": [r["nll_sum"] for r in doc["scitech_retention_nll"]],
        "ami_16_nll_sums": [r["nll_sum"] for r in doc["ami_heldout_nll"]],
    }


def prepare(
    workspace: Path,
    stage_a2_payload: Path,
    stage_a2_results: Path,
    stage_b1_results: Path,
    model_dir: Path,
    output_prefix: Path,
    published: Path,
):
    from transformers import PreTrainedTokenizerFast

    protocol = read_json(PROTOCOL)
    g1 = read_json(G1)
    probes = read_json(PROBES)
    mt_probes = read_json(MT_PROBES)
    verify_stage_a2_probes(probes, protocol)
    verify_stage_b2_multiturn_probes(mt_probes, protocol)

    corpus_doc = read_json(CORPUS)
    reps_path = workspace / "stage-b2-representations.json"
    if digest(reps_path) != corpus_doc["private_representations_sha256"]:
        raise ValueError("Private Stage B.2 representations digest mismatch")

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

    reps_by_id = {r["id"]: r for r in read_json(reps_path)}
    streams_payload = {}
    streams_manifest = {}
    stream_tokens_sha256 = {}

    for theme in ("food", "scitech"):
        theme_doc = corpus_doc["themes"][theme]
        rows = []
        meta_rows = []
        cum = 0
        for rec in theme_doc["records"]:
            eid = rec["id"]
            text = reps_by_id[eid]["concat"]
            expected_text_sha = rec["concat_sha256"]
            if hashlib.sha256(text.encode()).hexdigest() != expected_text_sha:
                raise ValueError(f"Stream {theme} text digest mismatch on {eid}")
            ex = encode_window(text, tokenizer, context - 2, context)
            if len(ex["input_ids"]) != rec["sequence_tokens"] or ex["supervised_tokens"] != rec["supervised_tokens"]:
                raise ValueError(f"Stream {theme} token count mismatch on {eid}")
            if json_digest(ex) != rec["tokens_sha256"]:
                raise ValueError(f"Stream {theme} example digest mismatch on {eid}")
            cum += ex["supervised_tokens"]
            rows.append({
                "exposure_index": rec["exposure_index"],
                "experience_id": eid,
                "theme": theme,
                "segment_role": rec["segment_role"],
                "text_sha256": expected_text_sha,
                "example": ex,
            })
            meta_rows.append({
                "exposure_index": rec["exposure_index"],
                "experience_id": eid,
                "theme": theme,
                "segment_role": rec["segment_role"],
                "text_sha256": expected_text_sha,
                "sequence_tokens": len(ex["input_ids"]),
                "supervised_tokens": ex["supervised_tokens"],
                "cumulative_supervised_tokens": cum,
                "tokens_sha256": json_digest(ex),
            })
        streams_payload[theme] = rows
        examples = [r["example"] for r in rows]
        stream_tokens_sha256[theme] = json_digest(examples)
        streams_manifest[theme] = {
            "label": protocol["streams"][theme]["label"],
            "exposure_order": [r["experience_id"] for r in rows],
            "prefix_tokens_sha256": json_digest(examples[:32]),
            "stream_tokens_sha256": stream_tokens_sha256[theme],
            "total_supervised_tokens": cum,
            "checkpoint_supervised_tokens": {
                str(cp): sum(m["supervised_tokens"] for m in meta_rows[:cp])
                for cp in protocol["checkpoints"]
            },
            "max_sequence_tokens": max(m["sequence_tokens"] for m in meta_rows),
            "exposures": meta_rows,
        }

    ret_by_theme = build_stage_b2_retention_probes(corpus_doc, sa2_arms, workspace, tokenizer, context)
    heldout = read_json(sa2_heldout_path)
    held_examples = [encode_window(row["target_text"], tokenizer, context - 2, context) for row in heldout]

    sa2_template = read_json(stage_a2_results / "evaluation" / "template-check.json")
    foundation_sha256 = sa2_template["foundation_sha256"]
    b1_template = read_json(stage_b1_results / "evaluation" / "template-check.json")
    if b1_template["foundation_sha256"] != foundation_sha256:
        raise ValueError("Stage A.2 and Stage B.1 foundation_sha256 disagree")

    all_nll_refs = {
        "base": _extract_nll_ref(stage_a2_results / "evaluation" / "base.json", "stage-a2/base"),
    }
    for run_id, (src_kind, src_rid) in PARENT_SOURCES.items():
        base_res = stage_a2_results if src_kind == "stage_a2" else stage_b1_results
        all_nll_refs[f"{run_id}-step-32"] = _extract_nll_ref(
            base_res / "evaluation" / f"{src_rid}-step-32.json",
            f"{src_kind}/{src_rid}-step-32",
        )

    def strip_example(plist):
        return [{k: v for k, v in p.items() if k != "example"} for p in plist]

    protocol_files = {str(p): digest(p) for p in (G1, PROTOCOL, PROBES, MT_PROBES, MODEL_HASHES)}
    source_manifest_hashes = {
        str(p): digest(p)
        for p in (STAGE_A2_MANIFEST, STAGE_B1_MANIFEST, RIGHTS_AUDIT, SELECTION, CORPUS, MATCHING, EXTRACTION)
    }

    worker_summaries = {}
    all_parent_meta = {}
    streams_blob = {
        "streams": streams_payload,
        "food_retention_probes": ret_by_theme["food"],
        "scitech_retention_probes": ret_by_theme["scitech"],
    }

    for worker_id, worker_plan in protocol["workers"].items():
        out_dir = Path(f"{output_prefix}-{worker_id}")
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(mode=0o700, parents=True)

        parent_dir = out_dir / "parent_checkpoints"
        parent_dir.mkdir(mode=0o700)
        parent_meta = {}
        parent_files = {}

        needed_parents = [r["run_id"] for r in worker_plan["runs"] if r["start_mode"] == "continue"]
        for run_id in needed_parents:
            src_kind, src_rid = PARENT_SOURCES[run_id]
            base_res = stage_a2_results if src_kind == "stage_a2" else stage_b1_results
            src_rep = base_res / f"{src_rid}.json"
            src_ckpt = base_res / src_rid / "step-32"
            dst_rep = parent_dir / f"{run_id}.json"
            dst_ckpt = parent_dir / run_id / "step-32"
            shutil.copy2(src_rep, dst_rep)
            shutil.copytree(src_ckpt, dst_ckpt)

            parent_files[f"{run_id}.json"] = digest(dst_rep)
            for fp in sorted(dst_ckpt.iterdir()):
                parent_files[f"{run_id}/step-32/{fp.name}"] = digest(fp)

            ckpt_manifest = read_json(dst_ckpt / "manifest.json")
            rep_doc = read_json(dst_rep)
            if ckpt_manifest["next_ordinal"] != 32:
                raise ValueError(f"Parent checkpoint {run_id} next_ordinal != 32")
            meta_entry = {
                "source_kind": src_kind,
                "source_run_id": src_rid,
                "parent_step": 32,
                "checkpoint_manifest_sha256": digest(dst_ckpt / "manifest.json"),
                "expected_contract": ckpt_manifest["contract"],
                "expected_snapshot_32_adapter_sha256": rep_doc["checkpoint_snapshots"]["32"]["adapter_sha256"],
            }
            parent_meta[run_id] = meta_entry
            all_parent_meta[run_id] = meta_entry

        worker_nll_refs = {"base": all_nll_refs["base"]}
        for run_id in worker_plan["reused_step32_evals"]:
            worker_nll_refs[f"{run_id}-step-32"] = all_nll_refs[f"{run_id}-step-32"]

        write_json(out_dir / "streams.json", streams_blob)
        shutil.copy2(sa2_heldout_path, out_dir / "heldout.json")

        worker_manifest = {
            "experiment": protocol["experiment"],
            "worker_id": worker_id,
            "worker_plan": worker_plan,
            "protocol": protocol,
            "foundation": g1["foundation"],
            "foundation_sha256": foundation_sha256,
            "model_context": context,
            "protocol_files": protocol_files,
            "source_manifest_hashes": source_manifest_hashes,
            "expected_ami_heldout_sha256": read_json(HISTORICAL)["files"]["heldout.json"],
            "heldout_order": [row["experience_id"] for row in heldout],
            "heldout_tokens_sha256": json_digest(held_examples),
            "parent_checkpoints": parent_meta,
            "parent_checkpoint_files": parent_files,
            "eval_nll_refs": worker_nll_refs,
            "streams": streams_manifest,
            "stream_tokens_sha256": stream_tokens_sha256,
            "food_retention_probes": strip_example(ret_by_theme["food"]),
            "scitech_retention_probes": strip_example(ret_by_theme["scitech"]),
            "payload_files": {name: digest(out_dir / name) for name in ("streams.json", "heldout.json")},
        }
        write_json(out_dir / "manifest.json", worker_manifest)

        # Fail-closed validation of each per-worker payload right after creation.
        validate_inputs(out_dir, tokenizer)

        total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
        worker_summaries[worker_id] = {
            "label": worker_plan["label"],
            "fleet_selector": worker_plan["fleet_selector"],
            "manifest_sha256": digest(out_dir / "manifest.json"),
            "payload_files": worker_manifest["payload_files"],
            "parent_checkpoints": list(parent_meta),
            "payload_total_bytes": total_bytes,
            "payload_total_mib": round(total_bytes / (1024**2), 2),
        }
        print(
            f"Prepared & verified {worker_id} at {out_dir} "
            f"({worker_summaries[worker_id]['payload_total_mib']:.2f} MiB, "
            f"parents={len(parent_meta)}, manifest={worker_summaries[worker_id]['manifest_sha256'][:16]}...)"
        )

    if published:
        published.parent.mkdir(parents=True, exist_ok=True)
        write_json(published, {
            "experiment": protocol["experiment"],
            "protocol": protocol,
            "foundation": g1["foundation"],
            "foundation_sha256": foundation_sha256,
            "model_context": context,
            "protocol_files": protocol_files,
            "source_manifest_hashes": source_manifest_hashes,
            "expected_ami_heldout_sha256": read_json(HISTORICAL)["files"]["heldout.json"],
            "heldout_order": [row["experience_id"] for row in heldout],
            "heldout_tokens_sha256": json_digest(held_examples),
            "parent_checkpoints": all_parent_meta,
            "eval_nll_refs": all_nll_refs,
            "streams": streams_manifest,
            "stream_tokens_sha256": stream_tokens_sha256,
            "food_retention_probes": strip_example(ret_by_theme["food"]),
            "scitech_retention_probes": strip_example(ret_by_theme["scitech"]),
            "workers": worker_summaries,
        })
        print(f"Published unified Stage B.2 input manifest at {published}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path(".local/open-video"))
    parser.add_argument("--stage-a2-payload", type=Path, default=Path(".local/open-video/stage-a2-payload"))
    parser.add_argument("--stage-a2-results", type=Path, default=Path(".local/open-video/stage-a2-run/collected/results"))
    parser.add_argument("--stage-b1-results", type=Path, default=Path(".local/open-video/stage-b1-complete/results"))
    parser.add_argument("--model-dir", type=Path, default=Path(".local/gemma-g0-metadata"))
    parser.add_argument("--output-prefix", type=Path, default=Path(".local/open-video/stage-b2-payload"))
    parser.add_argument("--published", type=Path, default=Path("results/open-video/stage-b2/input-manifest.json"))
    args = parser.parse_args()
    prepare(
        args.workspace,
        args.stage_a2_payload,
        args.stage_a2_results,
        args.stage_b1_results,
        args.model_dir,
        args.output_prefix,
        args.published,
    )


if __name__ == "__main__":
    main()
