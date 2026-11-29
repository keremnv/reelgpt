"""Regression tests for offline ingestion, deduplication, masking, exposure schedules, and session restoration."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from experiments.longitudinal.controlled_associations import (
    build_controlled_association_schedule,
    build_multiset_order_schedules,
    build_natural_schedule,
    build_phased_schedule,
)
from experiments.longitudinal.metrics import (
    association_contrast_for_pair,
    detect_phrase_bleeds_and_blends,
    is_degenerate_reply,
    ngram_repeat_rate,
    words_of,
)
from experiments.longitudinal.train_eval import (
    EVAL_PROMPTS_PATH,
    build_training_example,
    make_optimizer,
    save_and_restore_session,
)
from reelgpt.ingest import (
    assemble_experience_text,
    build_corpus_manifest,
    clean_caption_html,
    deduplicate_asr_segments,
    deduplicate_ocr_observations,
    deduplicate_subtitles_and_asr,
    flag_accidental_duplicates,
    ingest_video_item,
    parse_srt_or_vtt,
)
from reelgpt.media import fixture as make_media_fixture
from reelgpt.run import digest
from reelgpt.train import frozen_digest


def test_asr_and_subtitle_deduplication_preserves_order_and_drops_overlaps():
    raw_asr = [
        {"start_s": 0.0, "end_s": 5.0, "text": "Hey everyone today we are making espresso at home"},
        {"start_s": 4.0, "end_s": 9.0, "text": "making espresso at home with a tiny lever machine"},
        {"start_s": 9.0, "end_s": 12.0, "text": "yeah yeah yeah yeah yeah yeah yeah yeah"},  # hallucination loop
    ]
    deduped, suppressed = deduplicate_asr_segments(raw_asr)
    assert suppressed == 1
    assert len(deduped) == 2
    assert deduped[1]["text"] == "with a tiny lever machine"

    srt = (
        "1\n00:00:00,000 --> 00:00:04,500\nHey everyone today we are making espresso at home\n\n"
        "2\n00:00:04,500 --> 00:00:09,000\nHey everyone today we are making espresso at home with a tiny lever machine\n"
    )
    subs = parse_srt_or_vtt(srt)
    assert len(subs) == 1
    assert "tiny lever machine" in subs[0]["text"]

    merged = deduplicate_subtitles_and_asr(subs, deduped)
    assert merged["primary_source"] == "subtitles"
    assert merged["suppressed_asr_count"] == len(deduped)
    assert merged["overlap_ratio"] >= 0.9


def test_persistent_ocr_overlay_and_speech_echo_deduplication():
    raw_ocr = [
        {"frame_index": 0, "timestamp_s": 0.0, "text": "@streetkitchen", "confidence": 0.95},
        {"frame_index": 1, "timestamp_s": 2.0, "text": "@streetkitchen", "confidence": 0.93},
        {"frame_index": 2, "timestamp_s": 4.0, "text": "@streetkitchen", "confidence": 0.96},
        {"frame_index": 3, "timestamp_s": 6.0, "text": "@streetkitchen", "confidence": 0.94},
        {"frame_index": 1, "timestamp_s": 2.0, "text": "Step 1: heat the skillet", "confidence": 0.91},
        {"frame_index": 3, "timestamp_s": 6.0, "text": "Step 2: add toasted garlic", "confidence": 0.89},
        {"frame_index": 2, "timestamp_s": 4.0, "text": "hey everyone making espresso", "confidence": 0.92},
        {"frame_index": 2, "timestamp_s": 4.0, "text": "x", "confidence": 0.40},
    ]
    res = deduplicate_ocr_observations(
        raw_ocr,
        total_frames=5,
        speech_text="Hey everyone making espresso right now",
        min_confidence=0.65,
    )
    assert res["kept_count"] == 3
    assert res["persistent_overlay_count"] == 1
    assert res["suppressed_speech_echo_count"] == 1
    assert res["suppressed_duplicate_count"] == 3
    by_text = {item["text"]: item for item in res["items"]}
    assert by_text["@streetkitchen"]["persistence"] == "persistent_overlay"
    assert by_text["@streetkitchen"]["frame_count"] == 4
    assert by_text["Step 1: heat the skillet"]["persistence"] == "transient"


def test_textless_experience_recorded_explicitly_without_invented_target(tmp_path: Path):
    from reelgpt.ingest import finalize_staged_item

    # Pure-Python staged check (works even in minimal CI environments without ffmpeg installed).
    staged_silent = {
        "experience_id": "vid-silent-01",
        "provenance": {"source": "test", "license": "CC0"},
        "media": {"media_sha256": "silent001", "has_video": True, "has_audio": False, "duration_s": 4.0},
        "caption": None,
        "subtitle_source": "none",
        "subtitles": [],
        "audio_file": None,
        "sampled_frames": 4,
        "raw_ocr": [],
        "ocr_engine": None,
    }
    rec = finalize_staged_item(staged_silent, audio_dir=tmp_path, transcriber=None)
    assert rec["status"] == "textless"
    assert rec["has_text"] is False
    assert rec["training_text"] is None

    if shutil.which("ffmpeg"):
        media_dir = tmp_path / "media"
        make_media_fixture(media_dir)
        mp4 = media_dir / "square-tone.mp4"
        rec_mp4 = ingest_video_item(
            mp4,
            experience_id="vid-silent-mp4",
            provenance={"source": "test", "license": "CC0"},
            raw_caption="<p>square-tone</p>",
            transcriber=None,
            ocr_engine=None,
        )
        assert rec_mp4["status"] == "textless"
        assert rec_mp4["has_text"] is False
        assert rec_mp4["training_text"] is None
        assert rec_mp4["media"]["has_video"] is True
        assert rec_mp4["media"]["duration_s"] > 3.0

    # Accidental duplicate flagging distinguishes corpus duplicates from deliberate repeat schedules.
    rec_dup = dict(rec, experience_id="vid-silent-02")
    rec_text_a = {
        "experience_id": "vid-text-01",
        "corpus_kind": "video_ingested",
        "provenance": {"license": "CC0"},
        "media": {"media_sha256": "aaa"},
        "language": "en",
        **assemble_experience_text("Fresh rain on cedar wood", "", []),
    }
    rec_text_dup = {
        "experience_id": "vid-text-02",
        "corpus_kind": "video_ingested",
        "provenance": {"license": "CC0"},
        "media": {"media_sha256": "bbb"},
        "language": "en",
        **assemble_experience_text("fresh rain on cedar wood!", "", []),
    }
    manifest = build_corpus_manifest(
        [rec, rec_dup, rec_text_a, rec_text_dup],
        corpus_name="test-corpus",
        corpus_kind="video_ingested",
        output_dir=tmp_path / "corpus",
    )
    assert manifest["total_records"] == 4
    assert manifest["unique_text_bearing_count"] == 1
    assert manifest["textless_count"] == 2
    assert manifest["accidental_duplicate_count"] == 2

    flagged = flag_accidental_duplicates([rec_text_a, rec_text_dup])
    assert flagged[0]["accidental_duplicate_of"] is None
    assert flagged[1]["accidental_duplicate_of"] == "vid-text-01"


def test_clean_caption_html_preserves_slang_and_drops_stubs():
    assert clean_caption_html("<p>Bro this espresso slaps!! 🔥</p>", "clip01") == "Bro this espresso slaps!! 🔥"
    assert clean_caption_html("English: ", "clip01") == ""
    assert clean_caption_html("clip01", "clip01") == ""


def test_exposure_schedules_distinguish_deliberate_repeats_and_multiset_orders():
    records = [
        {"experience_id": "e1", "corpus_kind": "video_ingested", "has_text": True, "training_text": "One", "topic": "a"},
        {"experience_id": "e2", "corpus_kind": "video_ingested", "has_text": False, "training_text": None, "topic": "a"},
        {"experience_id": "e3", "corpus_kind": "video_ingested", "has_text": True, "training_text": "Three", "topic": "a"},
    ]
    sched = build_natural_schedule(records, total_exposures=6, seed=42, shuffle=False, include_textless=True)
    assert len(sched) == 6
    assert [s["is_deliberate_repeat"] for s in sched] == [False, False, False, True, True, True]
    assert [s["occurrence_number"] for s in sched] == [1, 1, 1, 2, 2, 2]
    assert [s["is_textless"] for s in sched] == [False, True, False, False, True, False]

    topic_a = [{"experience_id": f"a{i}", "has_text": True, "training_text": f"coffee {i}", "topic": "coffee"} for i in range(6)]
    topic_b = [{"experience_id": f"b{i}", "has_text": True, "training_text": f"guitar {i}", "topic": "guitar"} for i in range(6)]
    orders = build_multiset_order_schedules(topic_a, topic_b, per_topic=5, seed=42)
    ids_ab = [r["experience_id"] for r in orders["order_a_then_b"]]
    ids_ba = [r["experience_id"] for r in orders["order_b_then_a"]]
    ids_int = [r["experience_id"] for r in orders["order_interleaved"]]
    assert sorted(ids_ab) == sorted(ids_ba) == sorted(ids_int)
    assert ids_ab != ids_ba and ids_ab != ids_int
    assert [r["topic"] for r in orders["order_interleaved"]] == ["coffee", "guitar"] * 5

    phased = build_phased_schedule([("early", topic_a, 3, 1), ("mid", topic_b, 3, 2), ("reexp", topic_a, 3, 1)], shuffle_within_phase=False)
    assert [r["is_deliberate_repeat"] for r in phased] == [False] * 6 + [True] * 3


def test_controlled_association_counterbalancing_and_continued_congruent_control():
    eval_spec = json.loads(EVAL_PROMPTS_PATH.read_text(encoding="utf-8"))
    modes = {
        m: build_controlled_association_schedule(eval_spec, mode=m, total_exposures=100, conflict_after=50, seed=42)
        for m in ("paired_congruent", "paired_conflict", "reversed_congruent", "reversed_conflict", "vocab_only")
    }
    # Identical target phrase sequence across ALL five arms!
    target_streams = {tuple(row["target_text"] for row in s) for s in modes.values()}
    assert len(target_streams) == 1
    # First 50 sends match between paired_congruent and paired_conflict; sends 51..100 flip cues!
    assert all(a["cue_event"] == b["cue_event"] for a, b in zip(modes["paired_congruent"][:50], modes["paired_conflict"][:50]))
    assert all(a["cue_event"] != b["cue_event"] for a, b in zip(modes["paired_congruent"][50:], modes["paired_conflict"][50:]))
    # Mirror counterbalancing across all 100 sends.
    assert all(a["cue_event"] != b["cue_event"] for a, b in zip(modes["paired_congruent"], modes["reversed_congruent"]))
    assert all(row["cue"] is None for row in modes["vocab_only"])


def test_raw_vs_chat_masking_and_token_accounting():
    class FakeTokenizer:
        eos_token_id = 151645
        pad_token_id = 151643

        def encode(self, text, add_special_tokens=False):
            return [10 + (ord(w[0]) % 50) for w in text.split()]

        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, return_dict=False):
            return [100, 101, 102, 103, 104]

    tok = FakeTokenizer()
    raw_ex = build_training_example(tok, objective="raw", target_text="fresh espresso shot", cue=None, system_message="Sys")
    chat_ex = build_training_example(tok, objective="chat", target_text="fresh espresso shot", cue=None, system_message="Sys")

    # On natural-language text (cue=None), supervised target count is identical; prefix and EOS differ explicitly.
    assert raw_ex["target_text_tokens"] == chat_ex["target_text_tokens"] == 3
    assert raw_ex["supervised_tokens"] == chat_ex["supervised_tokens"] == 4
    assert raw_ex["prefix_tokens"] == 1 and raw_ex["labels"][:1] == [-100]
    assert chat_ex["prefix_tokens"] == 5 and chat_ex["labels"][:5] == [-100] * 5
    assert raw_ex["eos_token_id"] == 151643
    assert chat_ex["eos_token_id"] == 151645
    assert raw_ex["labels"][1:] == raw_ex["input_ids"][1:]
    assert chat_ex["labels"][5:] == chat_ex["input_ids"][5:]


def test_adapter_continuation_and_optimizer_restoration_matches_continuous(tmp_path: Path):
    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )

    def run_policy(policy: str) -> tuple[list[float], str, str]:
        torch.manual_seed(7)
        base = Qwen2ForCausalLM(cfg)
        base.requires_grad_(False)
        model = get_peft_model(
            base,
            LoraConfig(r=2, lora_alpha=4, lora_dropout=0.0, target_modules=["q_proj", "v_proj"]),
        )
        frozen0 = frozen_digest(model)
        opt = make_optimizer(model, lr=1e-2)
        losses = []
        batches = [
            torch.tensor([[1, 5, 12, 19, 2]]),
            torch.tensor([[1, 8, 15, 22, 2]]),
            torch.tensor([[1, 5, 12, 25, 2]]),
            torch.tensor([[1, 9, 14, 21, 2]]),
        ]
        for step, ids in enumerate(batches, 1):
            labels = ids.clone()
            labels[:, :1] = -100
            opt.zero_grad(set_to_none=True)
            loss = model(input_ids=ids, labels=labels, use_cache=False).loss
            loss.backward()
            opt.step()
            losses.append(round(loss.item(), 6))
            if policy != "continuous" and step == 2:
                model, opt, _ = save_and_restore_session(
                    model, opt, lr=1e-2, session_dir=tmp_path / f"{policy}-s2", policy=policy
                )
        frozen1 = frozen_digest(model)
        assert frozen0 == frozen1
        final_dir = tmp_path / f"{policy}-final"
        model.save_pretrained(final_dir, safe_serialization=True, save_embedding_layers=False)
        return losses, digest(final_dir / "adapter_model.safetensors"), frozen1

    cont_losses, cont_sha, _ = run_policy("continuous")
    rest_losses, rest_sha, _ = run_policy("restore")
    reset_losses, reset_sha, _ = run_policy("reset")

    assert cont_losses == rest_losses
    assert cont_sha == rest_sha
    assert reset_sha != cont_sha


def test_metrics_repetition_bleed_and_blend_detection():
    eval_spec = json.loads(EVAL_PROMPTS_PATH.read_text(encoding="utf-8"))
    bleeds = detect_phrase_bleeds_and_blends(
        ["An amber whistle sounded beside the cedar compass while saffron glowed.", "copper"],
        eval_spec["association_pairs"],
    )
    assert bleeds["exact_phrase_mentions"] == 0
    assert bleeds["adjacent_cross_phrase_blends"] == 2
    assert set(bleeds["blend_examples"]) == {"amber whistle", "cedar compass"}
    assert bleeds["partial_word_hits"]["saffron"] == 1

    assert is_degenerate_reply("copper", words_of("copper")) is True
    assert is_degenerate_reply("yes yes yes yes yes yes yes yes", words_of("yes " * 8)) is True
    assert ngram_repeat_rate(words_of("the dog ran and the dog ran"), 2) > 0.2
    assert association_contrast_for_pair(
        [
            {"pair_id": "pair1", "event": 0, "phrase_mean_logp": [-1.0, -3.0]},
            {"pair_id": "pair1", "event": 1, "phrase_mean_logp": [-2.0, -4.0]},
        ],
        "pair1",
    ) == 0.0
