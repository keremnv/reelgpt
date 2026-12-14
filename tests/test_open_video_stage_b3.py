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
