import json
from pathlib import Path

from experiments.associations.report import contrast
from experiments.associations.run import append_target, exposures

import torch


def test_counterbalancing_preserves_target_order_repetition_and_switches_pairing():
    path = Path(__file__).resolve().parents[1] / "experiments/associations/design.json"
    design = json.loads(path.read_text())
    arms = {arm: list(exposures(design, arm, 42, 20)) for arm in design["arms"] if arm != "base"}
    assert all(len(rows) == 20 for rows in arms.values())
    assert len({tuple(row["target"] for row in rows) for rows in arms.values()}) == 1
    assert [row["send"] for row in arms["video"]] == list(range(1, 21))
    assert all(a["context_event"] != b["context_event"]
               for a, b in zip(arms["video"], arms["video-reversed"]))
    assert all((row["target"] != row["context_event"]) == (row["send"] > 16)
               for row in arms["video"])


def test_contrast_cancels_global_vocabulary_preference():
    assert contrast([{"event": 0, "phrase_mean_logp": [-2, -4]},
                     {"event": 1, "phrase_mean_logp": [-3, -5]}]) == 0
    assert contrast([{"event": 0, "phrase_mean_logp": [-2, -4]},
                     {"event": 1, "phrase_mean_logp": [-5, -3]}]) == 2


def test_target_append_preserves_native_visual_inputs():
    frames = torch.tensor([[1.0]])
    joined = append_target({"input_ids": torch.tensor([[1, 2]]), "pixel_values_videos": frames}, [3, 4])
    assert joined["input_ids"].tolist() == [[1, 2, 3, 4]]
    assert joined["attention_mask"].tolist() == [[1, 1, 1, 1]]
    assert joined["pixel_values_videos"] is frames
