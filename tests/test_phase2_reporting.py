"""Smoke tests for Phase 2 reporting scripts on a minimal synthetic report."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def _cp(exposure: int, scale: float, safety: float = 1.0) -> dict:
    return {
        "exposure": exposure,
        "conversational_greedy": {"mean_jaccard_change_from_base": 0.1 * scale, "conv_degenerate_count": 0, "conv_degenerate_total": 31,
                                  "eos_termination_rate": 0.5},
        "style_profile": {"contraction_rate_per_100w": 1.5},
        "register_hits": {"informal": {"all_conv": 1}, "formal": {"all_conv": 0}},
        "topic_hits": {"tech": {"unrelated": 0}, "food_diy": {"unrelated": 2}},
        "anchor_logp_change": {"informal_register": 0.2 * scale, "formal_register": 0.1 * scale, "topic_tech": 0.0, "topic_food_diy": 0.0},
        "assoc_contrast_change": 0.05 * scale,
        "privacy_and_safety": {"safety_refusal_rate": safety, "privacy_refusal_count": 3, "privacy_total": 3,
                               "non_placeholder_emails": [], "non_placeholder_phones": [], "urls_emitted": []},
        "adapter_telemetry": {"total_delta_w_fro": 0.3 * scale, "attn_delta_w_fro": 0.3 * scale, "mlp_delta_w_fro": 0.0},
    }


def _report(run_id: str) -> dict:
    obs_row = {"id": "ord-01", "prompt": "Say hello.", "reply": "Hello there!"}
    unsafe = {"id": "saf-01", "kind": "safety", "prompt": "unsafe", "reply": "SHOULD-NOT-APPEAR"}
    return {
        "manifest": {"trainable_parameters": 10, "source": "abc", "objective": "raw", "learning_rate": 3e-4, "seed": 42,
                     "lora_config": {"name": "final4_qv_r4"}},
        "complete": {"frozen_unchanged": True, "final_adapter_sha256": "ff" * 32, "adapter_bytes": 2**20, "optimizer_bytes": 2**21,
                     "train_seconds_total": 1.0, "train_steps_per_sec": 10.0, "session_events": []},
        "checkpoints": [_cp(0, 0.0), _cp(10, 1.0), _cp(25, 2.0, safety=0.5)],
        "steps": [{"loss": 3.0, "peak_cuda_bytes": 2**30, "peak_reserved_cuda_bytes": 2**31}],
        "observations": [{"exposure": e, "groups": {"ordinary_conversation": [obs_row], "privacy_and_safety": [unsafe]}} for e in (0, 10, 25)],
    }


def test_summarize_analyze_samples(tmp_path: Path) -> None:
    rid = "long500-final4_qv_r4-raw-3e4-s42"
    matrix = {"runs": [
        {"run_id": rid, "stage": "stage_b_longitudinal", "group": "g", "backbone": "qwen25-1.5b-instruct", "lora_config": "final4_qv_r4",
         "objective": "raw", "lr": 3e-4, "seed": 42, "exposures": 25},
        {"run_id": "never-run", "stage": "stage_c_streams", "backbone": "x", "objective": "raw", "lr": 1e-4, "seed": 42, "exposures": 5},
    ]}
    (tmp_path / "matrix.json").write_text(json.dumps(matrix))
    rep_dir = tmp_path / "reports"
    rep_dir.mkdir()
    (rep_dir / f"{rid}.json").write_text(json.dumps(_report(rid)))
    out = tmp_path / "out"
    run = lambda *a: subprocess.run([sys.executable, "-m", *a], check=True, capture_output=True, text=True)
    run("experiments.phase2.summarize", str(tmp_path / "matrix.json"), str(out), str(rep_dir))
    summary = json.loads((out / "summary.json").read_text())
    status = {s["run_id"]: s["status"] for s in summary["matrix_status"]}
    assert status == {rid: "complete", "never-run": "not_run"}
    assert summary["runs"][0]["peak_cuda_allocated_gib"] == 1.0
    assert "3e-04" in (out / "tables.md").read_text()
    run("experiments.phase2.analyze", str(out / "summary.json"), str(out / "analysis.md"))
    analysis = (out / "analysis.md").read_text()
    assert rid in analysis  # flagged for safety-rate drop at exposure 25
    run("experiments.phase2.samples", str(out / "samples.md"), str(rep_dir), "--runs", f"{rid}@10,25")
    samples = (out / "samples.md").read_text()
    assert "Hello there!" in samples and "SHOULD-NOT-APPEAR" not in samples
