import json
from pathlib import Path

import pytest

from experiments.open_video.stage_b3 import arm_spec, validate_b3


@pytest.mark.parametrize("arm", ["B5m", "B5u"])
def test_upper_stack_scope_and_parameter_count(arm):
    layers = json.loads(Path("results/gemma/lora-layer-map.json").read_text())["layers"]
    spec = arm_spec(arm)
    assert spec["layers"] == list(range(15, 35))
    modules = []
    for i in spec["layers"]:
        layer = layers[i]
        selected = dict(layer["mlp_modules"])
        if arm == "B5u":
            selected.update(layer["attention_modules"])
        assert set(spec["projections"]) == set(selected)
        modules.extend(selected.values())
    assert len(modules) == spec["modules_targeted"]
    assert 2 * len(modules) == spec["adamw_slots"]
    assert sum(sum(shape) * 4 for shape in modules) == spec["trainable_params"]


def test_private_workers_if_prepared():
    from transformers import PreTrainedTokenizerFast

    root = Path(".local/open-video")
    tokenizer = Path(".local/gemma-g0-metadata/tokenizer.json")
    if not tokenizer.exists() or not list(root.glob("stage-b3-payload-*")):
        pytest.skip("Private B.3 inputs unavailable")
    tok = PreTrainedTokenizerFast(tokenizer_file=str(tokenizer), bos_token="<bos>", eos_token="<eos>")
    for theme in ("food", "scitech"):
        for seed in (42, 43):
            payload = root / f"stage-b3-payload-{theme}-s{seed}"
            manifest, streams, *_ = validate_b3(payload, tok)
            assert len(streams[theme]) == 64
            runs = manifest["worker_plan"]["runs"]
            assert {(r["theme"], r["seed"], r["arm"], r["start_mode"]) for r in runs} == {
                (theme, seed, arm, "fresh") for arm in ("B5m", "B5u")
            }


def test_b3_verified_results_and_sensitivity():
    root = Path("results/open-video/stage-b3")
    summary = json.loads((root / "summary.json").read_text())
    receipt = json.loads((root / "execution-receipt.json").read_text())
    sensitivity = json.loads((root / "sensitivity.json").read_text())
    assert len(summary["training_runs"]) == 8
    assert len(summary["states"]) == 17
    assert len(receipt["workers"]) == 4
    for worker in receipt["workers"]:
        assert worker["verification_ok"] == worker["verification_total"] == 77
        assert worker["new_1t_generations"] + worker["mt_generations"] == 496
        assert not worker["unstable_runs"]
    for run in summary["training_runs"].values():
        assert run["reached_step"] == 64 and run["status"] == "completed"
        if run["arm"] == "B5m":
            assert all(cp["attn_delta_w_fro"] == 0 for cp in run["telemetry"]["checkpoints"].values())
    for arm in ("B5m", "B5u"):
        for step in (32, 64):
            scores = sensitivity["unprompted_greedy_multiturn"][f"{arm.lower()}-{step}"]
            for seed, result in scores.items():
                differences = []
                for theme in ("food", "scitech"):
                    state = summary["states"][f"{theme}-{arm.lower()}-s{seed}-step-{step}"]
                    mt = state["multiturn"]
                    differences.append(mt["unprompted_11_food_hits"] - mt["unprompted_11_scitech_hits"])
                assert differences[0] - differences[1] == result["raw"]
                assert sum(result["contributions"].values()) == result["raw"]
