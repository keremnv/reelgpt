import json
import sys
from pathlib import Path

import pytest

from reelgpt.run import digest, run


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def read(path):
    return json.loads(path.read_text())


def test_round_trip(tmp_path):
    command = [sys.executable, "-m", "reelgpt.smoke"]
    config = FIXTURES / "smoke.json"
    probes = FIXTURES / "probes.json"
    training = FIXTURES / "tokens.json"
    assert run(tmp_path, "train", config, [probes, training], command) == 0
    original = tmp_path / "train"
    assert read(original / "manifest.json")["inputs_sha256"]["tokens.json"] == digest(training)
    assert len(read(original / "metrics.json")["loss"]) == 4

    checkpoint = [
        original / "base/config.json",
        original / "base/model.safetensors",
        original / "adapter/adapter_config.json",
        original / "adapter/adapter_model.safetensors",
    ]
    assert run(tmp_path, "restore", config, [probes, *checkpoint], [*command, "--evaluate-only"]) == 0
    assert read(tmp_path / "restore/evaluation.json") == read(original / "evaluation.json")["adapter"]
    with pytest.raises(FileExistsError):
        run(tmp_path, "train", config, [probes, training], command)


def test_failure_record(tmp_path):
    assert run(tmp_path, "failure", FIXTURES / "smoke.json", [], [sys.executable, "-c", "raise SystemExit(4)"]) == 4
    assert read(tmp_path / "failure/result.json")["exit_code"] == 4
