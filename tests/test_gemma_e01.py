import json
from pathlib import Path

import pytest

from experiments.gemma.e01.prepare import distribution, encode_window, token_index, verify_order


class Tokenizer:
    bos_token_id = 2
    eos_token_id = 1
    pad_token_id = 0

    def encode(self, text, *, add_special_tokens):
        return [10 + i for i in range(len(text.split()))]


def test_raw_windows_account_for_bos_and_eos_and_never_clip():
    ex = encode_window("original speech", Tokenizer(), cap=2, context=4)
    assert ex["input_ids"] == [2, 10, 11, 1]
    assert ex["labels"] == [-100, 10, 11, 1]
    index = token_index([{"experience_id": "id", "exposure_index": 1, "target_text": "original speech"}], [ex])
    assert distribution(index, 4)["supervised_tokens"] == 3
    assert distribution(index, 4)["max_context_fraction"] == 1
    with pytest.raises(ValueError, match="over-limit"):
        encode_window("original speech", Tokenizer(), cap=1, context=8)
    with pytest.raises(ValueError, match="over-limit"):
        encode_window("original speech", Tokenizer(), cap=2, context=3)


def test_schedule_validation_detects_duplicate_or_reordered_windows():
    rows = [{"experience_id": str(i), "phase": "meeting", "recorded_date": "2005-01-01", "start_s": i}
            for i in (1, 2)]
    verify_order(rows)
    with pytest.raises(ValueError, match="chronology"):
        verify_order(rows[::-1])
    with pytest.raises(ValueError, match="membership"):
        verify_order([rows[0], rows[0]])


def test_published_bundle_uses_portable_locks():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "results/gemma/e01/input-manifest.json").read_text())
    locks = manifest["protocol_files"]
    assert "experiments/ami/probes.json" in locks
    assert all(not Path(name).is_absolute() and (root / name).is_file() for name in locks)
