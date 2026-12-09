import math

import pytest

from experiments.gemma.e02.build_matrix import assemble, observed_time


@pytest.mark.parametrize("timestamp", [None, -1, math.inf, math.nan, True, "3.000", 101])
def test_unreliable_timestamps_stay_unplaced(timestamp):
    assert observed_time(timestamp, duration=100) is None


def test_four_arms_share_observation_content_and_only_d_prints_timestamps():
    extraction = {
        "caption": "Untimed creator note",
        "speech_merge": {"segments": [
            {"text": "Ferry arrived", "start_s": 2.35},
            {"text": "A missing clock", "start_s": None},
        ]},
        "ocr": {"items": [
            {"text": "Gate closes", "first_seen_s": 1.234},
            {"text": "Board now", "first_seen_s": 2.35},
            {"text": "Last call", "first_seen_s": 100},
        ]},
    }
    views, shared = assemble(extraction, 10)
    assert list(shared) == ["caption", "speech", "ocr"]
    assert views["A"] == "Untimed creator note\n\nFerry arrived A missing clock\n\nGate closes\nBoard now\nLast call"
    assert views["B"].startswith("[Caption]\nUntimed creator note\n\n[Speech]\nFerry arrived")
    assert views["C"].splitlines()[2:] == [
        "[On-screen text] Gate closes", "[Speech] Ferry arrived", "[On-screen text] Board now",
        "[Speech] A missing clock", "[On-screen text] Last call",
    ]
    assert views["D"].splitlines()[2:] == [
        "[On-screen text] @1.234s Gate closes", "[Speech] @2.35s Ferry arrived",
        "[On-screen text] @2.35s Board now", "[Speech] A missing clock", "[On-screen text] Last call",
    ]
