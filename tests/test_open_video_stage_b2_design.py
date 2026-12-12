"""Design, Phase 1 corpus, and Phase 2 runner/telemetry integrity tests for Open Video Stage B.2."""

import json
import math
import re
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

from experiments.open_video.stage_b2_prepare import (
    MT_PROBES,
    PROTOCOL,
    verify_stage_b2_multiturn_probes,
)
from experiments.open_video.stage_b2_run import (
    collect_module_gradients,
    compute_module_update_norms,
    run_multiturn_rollout,
    snapshot_lora_ab,
)
from reelgpt.run import digest

PROTOCOL_DOC = Path("docs/open-video-stage-b2-protocol.md")
CORPUS_DOC = Path("docs/open-video-stage-b2-corpus.md")
STAGE_A2_DIR = Path("results/open-video/stage-a2")
STAGE_B2_DIR = Path("results/open-video/stage-b2")

FORBIDDEN_DOMAIN_CUES = re.compile(
    r"\b(cook|cooking|food|recipe|kitchen|bake|baking|meal|chef|pasta|sauce|spice|dish|ingredient|"
    r"science|scientific|physics|chemistry|biology|technology|astronomy|quantum|experiment|laboratory|robot|computer|algorithm)\b",
    re.I,
)
FORBIDDEN_LICENCE_RE = re.compile(r"\b(nc|nd|non-commercial|fair use|all rights reserved)\b", re.I)


def test_stage_b2_protocol_locks_resolutions_and_keeps_baseline_unchanged():
    doc = PROTOCOL_DOC.read_text()
    # Phase 2 authorised at locked N=64, accepted baseline unchanged, B5a not promoted.
    assert "PHASE 2 AUTHORISED AT LOCKED `N = 64`" in doc
    assert "final4_qo_r4" in doc and "remains **unchanged**" in doc
    assert "`B5a` has **not** been promoted" in doc

    # Verified parameter counts & B0r24 scaling / update-norm investigation.
    for expected in ("131,072", "786,432", "794,624", "6,039,552", "final4_qo_r24_a48"):
        assert expected in doc
    assert "do not introduce `rsLoRA`" in doc
    assert "parameter-matched" in doc and "update-matched" in doc
    assert "0.73876" in doc and "0.80921" in doc and "2.46×" in doc

    # Locked corpus targets, multi-turn @32 & @N, 512 tokens, B5b Food continuation, and finalized AWS estimate.
    assert "N = 64" in doc and "N = 80" in doc and "N = 52" in doc
    assert "both exposure `32` and final exposure `N`" in doc
    assert "max_new_tokens_per_turn = 512" in doc
    assert "Mandatory direct upload and continuation (no replay of `1..32`)" in doc
    assert "USD 3.93" in doc and "USD 3.96" in doc and "USD 4.00" in doc
    assert CORPUS_DOC.is_file()
    corpus_md = CORPUS_DOC.read_text()
    assert "48,619" in corpus_md and "48,467" in corpus_md


def test_stage_b2_multiturn_probes_structure_neutrality_and_512_decoding():
    spec = json.loads(MT_PROBES.read_text())
    protocol = json.loads(PROTOCOL.read_text())
    verify_stage_b2_multiturn_probes(spec, protocol)
    assert spec["version"] == "STAGE-B2-MT-1"
    assert spec["status"] == "authorized"
    assert spec["system_message"] == "Respond to the user's message."
    assert spec["decoding"]["max_new_tokens_per_turn"] == 512
    assert spec["decoding"]["greedy_batch_size"] == 12
    assert spec["decoding"]["sampled_batch_size"] == 4

    rules = spec["session_rules"]
    assert rules["isolated_sessions"] is True
    assert rules["preserve_history_within_session"] is True
    assert rules["external_memory_or_retrieval"] is False
    assert rules["turns_per_session"] == 4
    assert rules["never_train_on_prompts_or_outputs"] is True

    sessions = spec["sessions"]
    assert list(sessions) == ["open_trajectory", "topic_return", "explanatory_style", "cross_association"]

    all_ids = []
    sampled_per_family = {}
    prompted_only_ids = []
    for family, rows in sessions.items():
        assert len(rows) == 3, family
        sampled_per_family[family] = sum(1 for r in rows if r.get("sample"))
        for row in rows:
            all_ids.append(row["id"])
            assert len(row["turns"]) == 4, row["id"]
            if row.get("prompted_association_only"):
                prompted_only_ids.append(row["id"])
            for turn_idx, text in enumerate(row["turns"], 1):
                match = FORBIDDEN_DOMAIN_CUES.search(text)
                assert match is None, f"Domain cue '{match.group(0)}' leaked into {row['id']} turn {turn_idx}"

    assert len(all_ids) == len(set(all_ids)) == 12
    assert all(cnt == 1 for cnt in sampled_per_family.values()), sampled_per_family
    assert prompted_only_ids == ["mt-a03"]


def test_stage_b2_protocol_json_and_worker_partition_completeness():
    protocol = json.loads(PROTOCOL.read_text())
    assert protocol["experiment"] == "gemma-open-video-stage-b2"
    assert protocol["authorized"] is True
    assert protocol["expected_exposures"] == 64
    assert protocol["checkpoints"] == [32, 48, 64]
    assert protocol["seeds"] == [42, 43]
    assert protocol["learning_rate"] == 0.0003
    assert protocol["replay"] is False
    assert protocol["aws_budget"]["maximum_approved_usd"] == 4.45

    arms = protocol["arms"]
    assert list(arms) == ["B0", "B0r24", "B5a", "B5b"]
    assert arms["B0"]["trainable_params"] == 131072
    assert arms["B0r24"]["trainable_params"] == 786432
    assert arms["B0r24"]["rank"] == 24 and arms["B0r24"]["alpha"] == 48
    assert arms["B5a"]["trainable_params"] == 794624
    assert arms["B5b"]["trainable_params"] == 6039552
    assert arms["B5b"]["gradient_checkpointing"] is True

    # Verify all 16 trajectories, 9 reused 1T states, 24 new 1T states, and 33 MT states are covered exactly once.
    all_runs = []
    reused_32 = []
    fresh_32 = []
    final_64 = []
    base_mt_workers = 0
    for wid, wplan in protocol["workers"].items():
        base_mt_workers += int(wplan["eval_base_mt"])
        reused_32.extend(wplan["reused_step32_evals"])
        fresh_32.extend(wplan["fresh_step32_evals"])
        final_64.extend(wplan["final_step64_evals"])
        for r in wplan["runs"]:
            all_runs.append((r["theme"], r["arm"], r["seed"], r["start_mode"], r["run_id"]))

    assert base_mt_workers == 1
    assert len(all_runs) == 16
    assert len({r[4] for r in all_runs}) == 16
    assert sum(1 for r in all_runs if r[3] == "continue") == 8
    assert sum(1 for r in all_runs if r[3] == "fresh") == 8
    assert len(reused_32) == 8 and len(fresh_32) == 8 and len(final_64) == 16
    assert set(reused_32) | set(fresh_32) == set(final_64)
    assert not (set(reused_32) & set(fresh_32))

    # Verify published input manifest exists and matches protocol hashes.
    manifest_path = STAGE_B2_DIR / "input-manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text())
    assert manifest["protocol_files"][str(PROTOCOL)] == digest(PROTOCOL)
    assert manifest["protocol_files"][str(MT_PROBES)] == digest(MT_PROBES)
    assert sorted(manifest["workers"]) == ["w1", "w2", "w3", "w4"]


def test_stage_b2_exact_o_r2_module_telemetry_matches_dense_frobenius():
    """Verify O(r^2) cumulative and single-step ||(alpha/r) B @ A||_F match dense Frobenius norms on CPU."""
    torch.manual_seed(1234)

    class MockLoraLinear(nn.Module):
        def __init__(self, d_in: int, d_out: int, rank: int):
            super().__init__()
            self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, rank, bias=False)})
            self.lora_B = nn.ModuleDict({"default": nn.Linear(rank, d_out, bias=False)})

    class MockModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleDict({
                "31": nn.ModuleDict({
                    "self_attn": nn.ModuleDict({
                        "q_proj": MockLoraLinear(64, 96, 24),
                        "o_proj": MockLoraLinear(96, 64, 24),
                    }),
                    "mlp": nn.ModuleDict({
                        "gate_proj": MockLoraLinear(64, 128, 4),
                    }),
                }),
            })

    model = MockModel()
    scaling = 2.0
    prev_ab = snapshot_lora_ab(model)

    # Simulate one gradient step with explicit dense reference calculation.
    dense_prev = {}
    dense_next = {}
    expected_g_a_sq = 0.0
    expected_g_b_sq = 0.0
    for key, mod in (
        ("L31.self_attn.q_proj", model.layers["31"]["self_attn"]["q_proj"]),
        ("L31.self_attn.o_proj", model.layers["31"]["self_attn"]["o_proj"]),
        ("L31.mlp.gate_proj", model.layers["31"]["mlp"]["gate_proj"]),
    ):
        A = mod.lora_A["default"].weight
        B = mod.lora_B["default"].weight
        dense_prev[key] = scaling * (B.detach().float() @ A.detach().float())
        A.grad = torch.randn_like(A) * 0.01
        B.grad = torch.randn_like(B) * 0.02
        expected_g_a_sq += float(A.grad.pow(2).sum().item())
        expected_g_b_sq += float(B.grad.pow(2).sum().item())

    grads = collect_module_gradients(model, detailed=True)
    assert abs(grads["g_A"] - math.sqrt(expected_g_a_sq)) < 1e-5
    assert abs(grads["g_B"] - math.sqrt(expected_g_b_sq)) < 1e-5
    assert len(grads["per_module"]) == 3

    with torch.no_grad():
        for key, mod in (
            ("L31.self_attn.q_proj", model.layers["31"]["self_attn"]["q_proj"]),
            ("L31.self_attn.o_proj", model.layers["31"]["self_attn"]["o_proj"]),
            ("L31.mlp.gate_proj", model.layers["31"]["mlp"]["gate_proj"]),
        ):
            mod.lora_A["default"].weight -= 0.1 * mod.lora_A["default"].weight.grad
            mod.lora_B["default"].weight -= 0.1 * mod.lora_B["default"].weight.grad
            dense_next[key] = scaling * (
                mod.lora_B["default"].weight.detach().float() @ mod.lora_A["default"].weight.detach().float()
            )

    norms = compute_module_update_norms(model, scaling, prev_ab=prev_ab, detailed=True, include_per_layer=True)
    for key in dense_next:
        ref_cum = float(torch.linalg.norm(dense_next[key], ord="fro").item())
        ref_step = float(torch.linalg.norm(dense_next[key] - dense_prev[key], ord="fro").item())
        assert abs(norms["per_module"][key]["delta_w_fro"] - ref_cum) < 1e-4, key
        assert abs(norms["per_module"][key]["step_delta_w_fro"] - ref_step) < 1e-4, key

    ref_attn = math.sqrt(
        sum(float(torch.linalg.norm(dense_next[k], ord="fro").item()) ** 2 for k in ("L31.self_attn.q_proj", "L31.self_attn.o_proj"))
    )
    ref_mlp = float(torch.linalg.norm(dense_next["L31.mlp.gate_proj"], ord="fro").item())
    assert abs(norms["attn_delta_w_fro"] - ref_attn) < 1e-4
    assert abs(norms["mlp_delta_w_fro"] - ref_mlp) < 1e-4
    assert "31" in norms["per_layer"]


def test_stage_b2_multiturn_rollout_feeds_own_replies_forward():
    """Verify run_multiturn_rollout feeds each session's own assistant replies across isolated 4-turn sessions."""

    class MockBatch(dict):
        def to(self, _device):
            return self

    class MockTok:
        def __init__(self):
            self.padding_side = "right"
            self.pad_token_id = 0
            self.eos_token_id = 2
            self.seen_histories = []

        def apply_chat_template(self, dialogues, **_kwargs):
            self.seen_histories.append([[dict(m) for m in d] for d in dialogues])
            lens = [sum(len(m["content"]) for m in d) for d in dialogues]
            width = max(lens)
            input_ids = torch.zeros((len(dialogues), width), dtype=torch.long)
            attn_mask = torch.zeros((len(dialogues), width), dtype=torch.long)
            for i, ln in enumerate(lens):
                input_ids[i, width - ln :] = 5
                attn_mask[i, width - ln :] = 1
            return MockBatch(input_ids=input_ids, attention_mask=attn_mask)

        def decode(self, tokens, skip_special_tokens=True):
            return f"toks:{len(tokens)}"

    class MockGenModel:
        def generate(self, input_ids, attention_mask=None, generation_config=None, **_kwargs):
            bsz = input_ids.shape[0]
            # Emit 2 content tokens + EOS token (2)
            gen = torch.tensor([[10, 11, 2]] * bsz, dtype=torch.long)
            return torch.cat([input_ids, gen], dim=1)

    sessions = [
        {"id": "mt-o01", "family": "open_trajectory", "title": "S1", "sample": True, "turns": ["u1", "u2", "u3", "u4"]},
        {"id": "mt-r01", "family": "topic_return", "title": "S2", "sample": False, "turns": ["a1", "a2", "a3", "a4"]},
    ]
    tok = MockTok()
    out = run_multiturn_rollout(
        MockGenModel(),
        tok,
        sessions,
        system_message="Respond to the user's message.",
        generation_config=SimpleNamespace(),
        eos_ids={2},
        device=torch.device("cpu"),
        batch_size=2,
        max_new_tokens_per_turn=512,
        sample_seed=982,
    )
    assert len(out) == 2
    assert len(tok.seen_histories) == 4
    # Turn 4 input history must contain: system + (user, assistant)*3 + user = 8 messages, with own prior replies fed forward!
    turn4_hist = tok.seen_histories[3][0]
    assert len(turn4_hist) == 8
    assert [m["role"] for m in turn4_hist] == ["system", "user", "assistant", "user", "assistant", "user", "assistant", "user"]
    assert turn4_hist[2]["content"] == "toks:2"
    assert all(len(s["turns"]) == 4 for s in out)
    assert all(t["eos_terminated"] and not t["cap_hit"] for s in out for t in s["turns"])


def test_stage_b2_phase1_rights_audit_exhausts_cache_and_enforces_strict_licensing():
    audit = json.loads((STAGE_B2_DIR / "rights-audit.json").read_text())
    cache = audit["cached_stage_a2_exhaustion"]
    assert cache["exhaustion_complete"] is True
    assert cache["total_unreviewed_cached_pageids"] == cache["audited_cached_pageids"] == 498

    eligible = [r for r in audit["records"] if r["status"] == "eligible"]
    assert len(eligible) == 170
    assert audit["eligible_by_theme"] == {"food": 84, "scitech": 86}

    seen_ids = set()
    seen_pids = set()
    seen_sha1s = set()
    for rec in eligible:
        assert rec["source"] == "Wikimedia Commons"
        assert rec["id"] not in seen_ids
        assert rec["source_id"] not in seen_pids
        assert rec["file_sha1"] not in seen_sha1s
        seen_ids.add(rec["id"])
        seen_pids.add(rec["source_id"])
        seen_sha1s.add(rec["file_sha1"])
        lic_blob = f"{rec['media_licence']} {rec['media_licence_url']}"
        assert FORBIDDEN_LICENCE_RE.search(lic_blob) is None, rec["id"]
        assert "usgov" not in lic_blob.lower() and "pd-nasa" not in lic_blob.lower(), rec["id"]
        assert rec["media_licence_url"], rec["id"]


def test_stage_b2_phase1_corpus_prefix_matching_and_privacy_invariants():
    corpus = json.loads((STAGE_B2_DIR / "corpus.json").read_text())
    selection = json.loads((STAGE_B2_DIR / "selection.json").read_text())
    matching = json.loads((STAGE_B2_DIR / "matching-report.json").read_text())
    extraction = json.loads((STAGE_B2_DIR / "extraction-report.json").read_text())
    a2_corpus = json.loads((STAGE_A2_DIR / "corpus.json").read_text())

    # Manifest digest chain integrity.
    assert corpus["selection_sha256"] == digest(STAGE_B2_DIR / "selection.json")
    assert corpus["matching_report_sha256"] == digest(STAGE_B2_DIR / "matching-report.json")
    assert corpus["extraction_report_sha256"] == digest(STAGE_B2_DIR / "extraction-report.json")
    assert corpus["rights_audit_sha256"] == digest(STAGE_B2_DIR / "rights-audit.json")
    assert corpus["prefix_verification"]["stage_a2_corpus_sha256"] == digest(STAGE_A2_DIR / "corpus.json")

    # Full extraction completeness (170/170 downloaded & extracted, 0 errors, full OCR+ASR+dedup ran).
    assert extraction["new_stage_b2_eligible_total"] == 170
    assert extraction["new_stage_b2_extracted_ok"] == 170
    assert extraction["new_stage_b2_extraction_errors"] == 0
    assert extraction["new_stage_b2_missing_or_download_failed"] == 0
    assert extraction["channels"]["ocr_kept_nonempty_count"] > 100
    assert extraction["channels"]["total_ocr_suppressed_duplicates"] > 0

    # Locked N = 64 with exact bit-exact Stage A.2 1..32 prefix preservation.
    assert corpus["experiences_per_theme"] == 64
    assert corpus["unique_experiences_total"] == 128
    assert corpus["checkpoints"] == [32, 48, 64]
    assert selection["feasible_n64"] is True
    assert selection["feasible_n80"] is False

    food = corpus["themes"]["food"]
    sci = corpus["themes"]["scitech"]
    assert food["prefix_tokens_sha256"] == "16c9075472f89ed61357150d02d81b2a89bd1640986dd65475a2b44294afdabb"
    assert sci["prefix_tokens_sha256"] == "8dba643a13682554899c1dfe208fca6858be74d41460035403910f06190e6a8e"
    assert food["exposure_order"][:32] == a2_corpus["arms"]["A"]["exposure_order"]
    assert sci["exposure_order"][:32] == a2_corpus["arms"]["B"]["exposure_order"]
    assert food["checkpoint_supervised_tokens"]["32"] == 21584
    assert sci["checkpoint_supervised_tokens"]["32"] == 21558

    # Disjoint themes, zero replay, creator diversity, English-only, <= 4,969 seq, tight matching gates.
    assert not (set(food["exposure_order"]) & set(sci["exposure_order"]))
    assert len(set(food["exposure_order"])) == 64
    assert len(set(sci["exposure_order"])) == 64
    assert food["unique_creators"] >= 36 and sci["unique_creators"] >= 36
    assert food["language_counts"] == {"en": 64}
    assert sci["language_counts"] == {"en": 64}
    assert food["max_sequence_tokens"] <= 4969
    assert sci["max_sequence_tokens"] <= 4969
    assert matching["sequence_length_ks"]["append_food_vs_scitech"] < 0.15
    assert matching["sequence_length_ks"]["total_food_vs_scitech"] < 0.15
    for cp in ("32", "48", "64"):
        assert matching["checkpoints_token_parity"][cp]["rel_diff_pct"] <= 3.0

    # Zero private extracted text leaked into committed public JSON files!
    for json_path in STAGE_B2_DIR.glob("*.json"):
        raw = json_path.read_text()
        assert '"_concat_text"' not in raw, json_path.name
        assert '"raw_ocr"' not in raw, json_path.name
        assert '"concat":' not in raw, json_path.name
        assert '"temporal":' not in raw, json_path.name
        assert '"base_reply"' not in raw, json_path.name
        assert '"state_reply"' not in raw, json_path.name


def test_stage_b2_phase2_results_receipt_and_invariants():
    summary_path = STAGE_B2_DIR / "summary.json"
    receipt_path = STAGE_B2_DIR / "execution-receipt.json"
    results_doc = Path("docs/open-video-stage-b2-results.md")
    assert summary_path.is_file() and receipt_path.is_file() and results_doc.is_file()

    summary = json.loads(summary_path.read_text())
    receipt = json.loads(receipt_path.read_text())
    md = results_doc.read_text()

    assert summary["experiment"] == "gemma-open-video-stage-b2"
    assert summary["gate1_verification"]["passed"] is True
    assert summary["gate2_verification"]["passed"] is True
    assert len(summary["states_order"]) == 33
    assert len(summary["training_runs"]) == 16
    assert all(r["status"] == "completed" and r["reached_step"] == 64 for r in summary["training_runs"].values())

    # Exact cross-worker parity across all 4 workers and 0 unstable runs.
    for wid, comp in summary["worker_completed"].items():
        assert comp["unstable_runs"] == [], wid
        for sid, pcheck in comp["parity_checks"].items():
            assert all(v <= 1e-4 for v in pcheck.values()), (wid, sid, pcheck)

    # All 33 states passed 2/2 single-turn instruction checks.
    for sid in summary["states_order"]:
        assert summary["states"][sid]["single_turn"]["instruction_checks"]["passed"] == 2, sid

    # Verify execution receipt totals, SHA-256 verification counts, and budget adherence.
    completed_workers = [w for w in receipt["workers"] if w["status"] == "completed"]
    assert len(completed_workers) == 4
    assert sum(w["verification_ok"] for w in completed_workers) == sum(w["verification_total"] for w in completed_workers) == 470
    assert sum(w["new_1t_generations"] for w in completed_workers) == 1440
    assert sum(w["mt_generations"] for w in completed_workers) == 2112
    assert receipt["total_estimated_list_cost_usd"] <= 5.30

    # Baseline unchanged & no premature promotion.
    assert "final4_qo_r4" in md and "remains unchanged" in md
    assert "neither `B5a` nor `B5b` has been promoted" in md

