import pytest

from reelgpt.ingest import deduplicate_asr_segments, finalize_staged_item, parse_srt_or_vtt


@pytest.mark.parametrize(
    "text,kept",
    [
        (
            "Am frühen Morgen stand eine kleine Fähre am alten Anleger. Die Ampel wechselte, "
            "aber am anderen Ufer war der Nebel noch dicht. Kurz darauf fuhr die erste Fähre los, "
            "und die Leute auf dem Deck hörten die Glocke vom Dorf. Hinter den Häusern kam "
            "langsam die Sonne hervor, während der Wind die letzten Blätter über die Straße trieb.",
            True,
        ),
        ("hold on wait wait wait no no no", True),
        ("No! No! No! No! No! No!", True),
        ("no yes " * 8, False),
        ("Mae'r ddweud " + "yn ymddiadol " * 12, False),
        ("あ" * 40, False),
        ("hear that " + "z" * 24, False),
    ],
)
def test_asr_dedup_keeps_narration_and_discards_runaway_loops(text, kept):
    segment = {"text": text, "start_s": 0.0, "end_s": 28.0, "confidence": 0.96}
    segments, _ = deduplicate_asr_segments([segment])
    assert bool(segments) == kept


def test_webvtt_minute_timestamps_and_srt_hour_timestamps():
    cues = parse_srt_or_vtt(
        "WEBVTT\n\n00:01.234 --> 00:02.345 align:start\nhey hey\n\n"
        "2\n00:01:03,000 --> 00:01:04,000\nhello again\n"
    )
    assert cues == [
        {"start_s": 1.234, "end_s": 2.345, "text": "hey hey"},
        {"start_s": 63.0, "end_s": 64.0, "text": "hello again"},
    ]


@pytest.mark.parametrize("accepted, expected", [(False, "fr"), (True, "br")])
def test_language_falls_back_after_asr_rejection(monkeypatch, tmp_path, accepted, expected):
    monkeypatch.setattr("reelgpt.ingest.read_wav_float32", lambda path: [0.1])

    class Transcriber:
        def transcribe(self, audio):
            segment = {"text": "bonjour", "start_s": 0.0, "end_s": 1.0}
            return {"detected_language": "br", "raw_segments": [segment], "segments": [segment] if accepted else []}

    record = finalize_staged_item(
        {
            "experience_id": "sample",
            "media": {"has_audio": True},
            "provenance": {"language": "fr"},
            "audio_file": "sample.wav",
        },
        audio_dir=tmp_path,
        transcriber=Transcriber(),
    )
    assert record["language"] == expected
    assert record["extraction"]["asr"]["detected_language"] == "br"


def test_failed_audio_decode_is_recorded_separately_from_no_audio(tmp_path):
    record = finalize_staged_item(
        {"experience_id": "sample", "media": {"has_audio": True}, "provenance": {}},
        audio_dir=tmp_path,
        transcriber=None,
    )
    assert record["extraction"]["asr"]["filtered_reason"] == "audio_decode_failed"


def test_runaway_combining_marks_are_checked_before_token_matching():
    runaway = "ស" + "\u17d2" * 25
    genuine = "សូមរង់ចាំ " * 3
    assert deduplicate_asr_segments([{"text": runaway}])[0] == []
    assert deduplicate_asr_segments([{"text": genuine}])[0][0]["text"] == genuine.strip()


def test_genuine_repeated_phrase_survives_nonoverlapping_asr_chunks():
    segments = [
        {"start_s": 1.0, "end_s": 2.0, "text": "wait wait"},
        {"start_s": 5.0, "end_s": 7.0, "text": "wait wait"},
    ]
    assert deduplicate_asr_segments(segments) == (segments, 0)


def test_short_ocr_match_does_not_remove_longer_distinct_observations(tmp_path):
    from reelgpt.ingest import format_training_representations

    texts = ["Type", "Provider type integer", "Provider type string"]
    items = [{"text": text, "first_seen_s": float(i)} for i, text in enumerate(texts)]
    revised = format_training_representations("", [], items)
    legacy = format_training_representations("", [], items, legacy_containment=True)
    assert revised["included_channels"] == ["ocr"]
    assert revised["training_text"] == "\n".join(texts)
    assert legacy["training_text"] == texts[0]

    record = finalize_staged_item({
        "experience_id": "ocr-only", "media": {"has_audio": False},
        "provenance": {}, "caption": "", "sampled_frames": 1,
        "raw_ocr": [{"text": "Boarding gate", "timestamp_s": 0.5, "frame_index": 0, "confidence": 0.9}],
    }, audio_dir=tmp_path, transcriber=None)
    assert record["has_text"] and record["included_channels"] == ["ocr"]
    assert record["extraction"]["asr"]["filtered_reason"] == "no_audio_stream"
