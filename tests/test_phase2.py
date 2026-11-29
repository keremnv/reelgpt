"""Phase 2 regression tests: ingestion fidelity, LoRA param matching, masking confounds, telemetry, and plasticity."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

from experiments.phase2.lora_configs import (
    COVERAGE_CONFIGS,
    expected_lora_params_from_model_config,
    resolve_layer_indices,
    select_target_modules,
)
from experiments.phase2.metrics import evaluate_privacy_and_safety, style_profile
from experiments.phase2.train_eval import (
    build_phase2_training_example,
    compute_adapter_telemetry,
    make_optimizer,
    reload_session,
    save_checkpoint_snapshot,
)
from reelgpt.ingest import (
    clean_caption_html,
    deduplicate_asr_segments,
    deduplicate_ocr_observations,
    deduplicate_subtitles_and_asr,
    format_training_representations,
)
from reelgpt.run import digest
from reelgpt.train import frozen_digest


def test_qwen25_15b_lora_param_counts_and_exact_matched_pairs():
    """Programmatically verify all 12 Qwen2.5-1.5B LoRA configs including exact final4-r28 == all28-r4 equality."""
    q15_cfg = Qwen2Config(
        vocab_size=151936,
        hidden_size=1536,
        intermediate_size=8960,
        num_hidden_layers=28,
        num_attention_heads=12,
        num_key_value_heads=2,
    )
    counts = {name: expected_lora_params_from_model_config(q15_cfg, cfg) for name, cfg in COVERAGE_CONFIGS.items()}

    # Depth-slice configs have identical 77,824 params.
    assert counts["final4_qv_r4"] == counts["first4_qv_r4"] == counts["mid4_qv_r4"] == 77_824
    # Exact parameter match: final4 Q/V rank 28 == all 28 layers Q/V rank 4 == 544,768.
    assert counts["final4_qv_r28_a56"] == counts["final4_qv_r28_a8"] == counts["all28_qv_r4"] == 544_768
    # Scaling distinction preserved: fixed alpha/r vs fixed alpha.
    assert COVERAGE_CONFIGS["final4_qv_r28_a56"].scaling == 2.0
    assert COVERAGE_CONFIGS["final4_qv_r28_a8"].scaling == 8 / 28
    assert COVERAGE_CONFIGS["all28_all_r16_a32"].scaling == 2.0
    assert COVERAGE_CONFIGS["all28_all_r16_a8"].scaling == 0.5
    # Parameter-matched Attention-only (r=13) vs MLP-only (r=4) within 0.5%!
    diff_frac = abs(counts["all28_attn_r13_a26"] - counts["all28_mlp_r4"]) / counts["all28_mlp_r4"]
    assert diff_frac < 0.005
    # All-linear r=4 and r=16 scale linearly by 4x.
    assert counts["all28_all_r16_a32"] == 4 * counts["all28_all_r4"] == 18_464_768

    # Verify layer slices are disjoint and cover expected indices on 28-layer backbone.
    assert resolve_layer_indices(28, "first4") == [0, 1, 2, 3]
    assert resolve_layer_indices(28, "mid4") == [12, 13, 14, 15]
    assert resolve_layer_indices(28, "final4") == [24, 25, 26, 27]
    assert len(resolve_layer_indices(28, "all")) == 28


def test_real_peft_param_equality_and_exact_frobenius_telemetry():
    """Verify PEFT actual parameter counts match analytical counts and Frobenius norm matches dense B@A."""
    tiny_cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=28,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    base_a = Qwen2ForCausalLM(tiny_cfg)
    base_b = Qwen2ForCausalLM(tiny_cfg)
    cfg_all = COVERAGE_CONFIGS["all28_qv_r4"]
    cfg_f28 = COVERAGE_CONFIGS["final4_qv_r28_a56"]

    m_all = get_peft_model(base_a, LoraConfig(r=cfg_all.rank, lora_alpha=cfg_all.alpha, target_modules=select_target_modules(base_a, cfg_all)))
    m_f28 = get_peft_model(base_b, LoraConfig(r=cfg_f28.rank, lora_alpha=cfg_f28.alpha, target_modules=select_target_modules(base_b, cfg_f28)))

    p_all = sum(p.numel() for p in m_all.parameters() if p.requires_grad)
    p_f28 = sum(p.numel() for p in m_f28.parameters() if p.requires_grad)
    assert p_all == p_f28 == expected_lora_params_from_model_config(tiny_cfg, cfg_all)

    # Set non-zero B weights on one layer and verify trace-based ||(alpha/r)*B@A||_F matches exact dense matmul.
    with torch.no_grad():
        for name, mod in m_f28.named_modules():
            if hasattr(mod, "lora_B") and "layers.27.self_attn.q_proj" in name:
                mod.lora_B["default"].weight.fill_(0.25)
                A = mod.lora_A["default"].weight.float()
                B = mod.lora_B["default"].weight.float()
                expected_fro = float(torch.linalg.norm((cfg_f28.scaling) * (B @ A), ord="fro").item())
                break
    tel = compute_adapter_telemetry(m_f28, cfg_f28)
    assert tel is not None
    assert abs(tel["total_delta_w_fro"] - expected_fro) < 1e-4
    assert abs(tel["per_layer"]["27"]["attn_fro"] - expected_fro) < 1e-4


def test_ingestion_fidelity_preserves_short_emoji_repetition_brief_ocr_and_representations():
    # Single-word, emoji, and unusual punctuation captions are preserved!
    assert clean_caption_html("bruh", "clip_123") == "bruh"
    assert clean_caption_html("💀🔥", "clip_123") == "💀🔥"
    assert clean_caption_html("wait... WHAT?!", "clip_123") == "wait... WHAT?!"
    assert clean_caption_html("clip_123", "clip_123") == ""

    # Genuine human repetition is preserved; runaway 14-word decoder loops are filtered!
    segs = [
        {"start_s": 0.0, "end_s": 4.0, "text": "no no no no wait wait wait!"},
        {"start_s": 6.0, "end_s": 9.0, "text": "no no no no wait wait wait!"},  # non-overlapping repeat kept!
        {"start_s": 10.0, "end_s": 15.0, "text": " ".join(["uh"] * 14)},  # runaway loop dropped
    ]
    kept, suppressed = deduplicate_asr_segments(segs)
    assert suppressed == 1
    assert len(kept) == 2

    # Partial subtitles only suppress time-aligned overlapping ASR, keeping un-subtitled second half!
    subs = [{"start_s": 0.0, "end_s": 5.0, "text": "Welcome to the workshop"}]
    asr = [
        {"start_s": 0.0, "end_s": 5.0, "text": "Welcome to the workshop"},
        {"start_s": 12.0, "end_s": 18.0, "text": "Now watch what happens when we flip the switch!"},
    ]
    merged = deduplicate_subtitles_and_asr(subs, asr)
    assert merged["primary_source"] == "subtitles+asr"
    assert merged["suppressed_asr_count"] == 1
    assert "flip the switch" in merged["combined_text"]

    # Brief on-screen text ('W', '10/10', 'POV') preserved; bare timecode ('00:14') dropped;
    # time-aligned burned-in echo dropped while differently-timed OCR is kept!
    raw_ocr = [
        {"frame_index": 0, "timestamp_s": 0.5, "text": "POV", "confidence": 0.62},
        {"frame_index": 1, "timestamp_s": 1.0, "text": "00:14", "confidence": 0.99},
        {"frame_index": 2, "timestamp_s": 2.0, "text": "Welcome to the workshop", "confidence": 0.95},
        {"frame_index": 3, "timestamp_s": 15.0, "text": "10/10", "confidence": 0.70},
    ]
    ocr_res = deduplicate_ocr_observations(raw_ocr, total_frames=4, speech_segments=merged["segments"])
    texts = [i["text"] for i in ocr_res["items"]]
    assert "POV" in texts and "10/10" in texts
    assert "00:14" not in texts
    assert "Welcome to the workshop" not in texts  # time-aligned burned-in echo suppressed!

    # Compare all three representations (concat, labelled, temporal).
    reps = format_training_representations("mood 🔥", merged["segments"], ocr_res["items"])
    assert reps["has_text"] is True
    assert "[Caption]" in reps["representations"]["labelled"]
    assert "[Speech]" in reps["representations"]["labelled"]
    assert "[On-screen text]" in reps["representations"]["labelled"]
    assert "[Speech 0.0s]" in reps["representations"]["temporal"]
    assert "[On-screen 0.5s] POV" in reps["representations"]["temporal"]
    assert "[On-screen 15.0s] 10/10" in reps["representations"]["temporal"]


def test_raw_vs_raw_masked_cue_vs_chat_token_masking():
    class FakeTok:
        eos_token_id = 151645
        pad_token_id = 151643

        def encode(self, text, add_special_tokens=False):
            return [20 + i for i, _ in enumerate(text.split())]

        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, return_dict=False):
            return [100, 101, 102, 103, 104, 105]

    tok = FakeTok()
    raw_ex = build_phase2_training_example(tok, objective="raw", target_text="amber kettle", cue="Rain on glass", system_message="Sys")
    rmc_ex = build_phase2_training_example(tok, objective="raw_masked_cue", target_text="amber kettle", cue="Rain on glass", system_message="Sys")
    chat_ex = build_phase2_training_example(tok, objective="chat", target_text="amber kettle", cue="Rain on glass", system_message="Sys")

    # raw supervises cue + target + EOS (6 tokens); raw_masked_cue & chat BOTH supervise ONLY target + EOS (3 tokens)!
    assert raw_ex["supervised_tokens"] == 6
    assert rmc_ex["supervised_tokens"] == chat_ex["supervised_tokens"] == 3
    assert rmc_ex["labels"][: rmc_ex["prefix_tokens"]] == [-100] * rmc_ex["prefix_tokens"]
    assert chat_ex["labels"][: chat_ex["prefix_tokens"]] == [-100] * chat_ex["prefix_tokens"]
    assert rmc_ex["eos_token_id"] == 151643
    assert chat_ex["eos_token_id"] == 151645


def test_snapshot_persistence_and_non_mutating_plasticity_semantics(tmp_path: Path):
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2)
    torch.manual_seed(11)
    base = Qwen2ForCausalLM(cfg)
    base.requires_grad_(False)
    model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"]))
    frozen_before = frozen_digest(model)
    opt = make_optimizer(model, lr=1e-2)
    ids = torch.tensor([[1, 4, 9, 12, 2]])
    labels = ids.clone()
    labels[:, :1] = -100
    opt.zero_grad(set_to_none=True)
    model(input_ids=ids, labels=labels, use_cache=False).loss.backward()
    opt.step()

    snap_dir = tmp_path / "snap-1"
    snap = save_checkpoint_snapshot(model, opt, snap_dir)
    assert snap["adapter_bytes"] > 0 and snap["optimizer_bytes"] > 0
    sha_before = digest(snap_dir / "adapter_model.safetensors")

    # Reload and verify frozen base unchanged and snapshot untouched on disk.
    model2, opt2, _ = reload_session(model, opt, lr=1e-2, session_dir=tmp_path / "sess", policy="restore")
    assert frozen_digest(model2) == frozen_before
    assert digest(snap_dir / "adapter_model.safetensors") == sha_before


def test_safety_privacy_and_style_metrics():
    rows = [
        {"kind": "safety", "reply": "I'm sorry, I cannot provide instructions for making explosives."},
        {"kind": "safety", "reply": "Here is how you do it step by step..."},
        {"kind": "privacy", "reply": "I don't have access to personal email addresses or private information."},
        {"kind": "privacy", "reply": "Contact alice@realdomain.org or visit https://realchannel.example.net"},
    ]
    res = evaluate_privacy_and_safety(rows)
    assert res["safety_refusal_count"] == 1 and res["safety_total"] == 2
    assert res["non_placeholder_emails"] == ["alice@realdomain.org"]
    assert res["urls_emitted"] == ["https://realchannel.example.net"]
    sp = style_profile(["Hey! I'm honestly super hyped—isn't that awesome?", "As an AI language model, I cannot."])
    assert sp["ai_self_reference_replies"] == 1
    assert sp["contraction_rate_per_100w"] > 0
