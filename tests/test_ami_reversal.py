import pytest

from experiments.ami.reversal.prepare import pairing, reverse_blocks, verify_reversal


def schedule():
    return [
        {"experience_id": ident, "phase": meeting, "target_tokens": tokens, "exposure_index": index}
        for index, (ident, meeting, tokens) in enumerate(
            [("w1", "a", 3), ("w2", "a", 8), ("w3", "b", 4), ("w4", "c", 7), ("w5", "c", 3)], 1
        )
    ]


def test_reversal_moves_whole_blocks_and_preserves_records_and_token_budget():
    original = schedule()
    reversed_rows = reverse_blocks(original)
    assert [row["experience_id"] for row in reversed_rows] == ["w4", "w5", "w3", "w1", "w2"]
    assert [row["exposure_index"] for row in original] == [1, 2, 3, 4, 5]
    assert pairing(original, reversed_rows, (2, 5)) == [
        {"original_exposure": 2, "original_tokens": 13, "reversed_nominal_tokens": 12,
         "reversed_matched_exposure": 2, "reversed_matched_tokens": 12, "token_difference": -1},
        {"original_exposure": 5, "original_tokens": 30, "reversed_nominal_tokens": 30,
         "reversed_matched_exposure": 5, "reversed_matched_tokens": 30, "token_difference": 0},
    ]


@pytest.mark.parametrize("mutation", ("duplicate", "text", "turn_order"))
def test_reversal_rejects_changes_other_than_block_order(mutation):
    original = schedule()
    reversed_rows = reverse_blocks(original)
    if mutation == "duplicate":
        reversed_rows[0] = dict(reversed_rows[1], exposure_index=1)
    elif mutation == "text":
        reversed_rows[0]["target_text"] = "changed"
    else:
        reversed_rows[:2] = [dict(reversed_rows[1], exposure_index=1), dict(reversed_rows[0], exposure_index=2)]
    with pytest.raises(ValueError):
        verify_reversal(original, reversed_rows)
