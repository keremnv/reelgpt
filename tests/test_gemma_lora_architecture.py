"""Regression tests for Track 2 Gemma 4 E2B IT LoRA architecture map and design records."""

import json
from pathlib import Path

LAYER_MAP = Path("results/gemma/lora-layer-map.json")
RESEARCH_DOC = Path("docs/gemma/lora-architecture-research.md")
PROTOCOL_DOC = Path("docs/gemma/lora-architecture-protocol.md")


def test_gemma_lora_layer_map_invariants():
    data = json.loads(LAYER_MAP.read_text())
    assert data["model_id"] == "google/gemma-4-E2B-it"
    assert data["model_revision"] == "4adf15748de9e1a0097b6274cee9c15836c41c37"
    assert data["total_parameters"] == 5_104_297_504

    arch = data["text_architecture"]
    assert arch["num_hidden_layers"] == 35
    assert arch["hidden_size"] == 1536
    assert arch["num_attention_heads"] == 8
    assert arch["num_key_value_heads"] == 1
    assert arch["first_kv_shared_layer"] == 15
    assert arch["num_kv_shared_layers"] == 20
    assert arch["kv_broadcast_sources"] == {"sliding_attention": 13, "full_attention": 14}
    assert arch["mlp_intermediate_size_kv_computing_L00_L14"] == 6144
    assert arch["mlp_intermediate_size_kv_shared_L15_L34"] == 12288

    layers = data["layers"]
    assert len(layers) == 35
    full_indices = [layer["layer_index"] for layer in layers if layer["layer_type"] == "full_attention"]
    assert full_indices == [4, 9, 14, 19, 24, 29, 34]

    for layer in layers:
        idx = layer["layer_index"]
        attn = layer["attention_modules"]
        if idx < 15:
            assert not layer["is_kv_shared"]
            assert set(attn) == {"q_proj", "k_proj", "v_proj", "o_proj"}
            assert layer["mlp_intermediate_size"] == 6144
            assert not layer["double_wide_mlp"]
        else:
            assert layer["is_kv_shared"]
            assert set(attn) == {"q_proj", "o_proj"}
            assert layer["kv_source_layer"] == (14 if layer["layer_type"] == "full_attention" else 13)
            assert layer["mlp_intermediate_size"] == 12288
            assert layer["double_wide_mlp"]
        assert set(layer["per_layer_embedding_modules"]) == {"per_layer_input_gate", "per_layer_projection"}


def test_gemma_lora_candidate_parameter_counts_and_ple_isolation():
    data = json.loads(LAYER_MAP.read_text())
    cands = {c["id"]: c for c in data["candidate_configurations"]}

    # Verify exact parameter-matched placement triplets (131,072 FP32 params, 3 sliding + 1 full).
    assert cands["C0_baseline_final4_qo_r4"]["trainable_params"] == 131_072
    assert cands["C1m_early_L01_04_qo_r4"]["trainable_params"] == 131_072
    assert cands["C4a_mid_kv_hub_L11_14_qo_r4"]["trainable_params"] == 131_072

    # Verify exact parameter-matched projection pair on L00-L03 (172,032 FP32 params).
    assert cands["C2m_early_first4_qv_r8"]["trainable_params"] == 172_032
    assert cands["C3_early_first4_qkvo_r4"]["trainable_params"] == 172_032

    # Verify text-scoped all-linear avoids PLE and multimodal leaks, while naive all-linear pitfall is recorded.
    assert cands["C5b_all35_all_linear_r4"]["modules_targeted"] == 205
    assert cands["C5b_all35_all_linear_r4"]["trainable_params"] == 6_039_552
    assert cands["C5b_all35_all_linear_r4"]["unintended_ple_modules"] == 0
    assert cands["C5b_all35_all_linear_r4"]["unintended_multimodal_modules"] == 0

    pitfall = cands["PITFALL_naive_all_linear_r4"]
    assert pitfall["modules_targeted"] == 525
    assert pitfall["unintended_ple_modules"] == 71
    assert pitfall["unintended_multimodal_modules"] == 249

    # Every non-pitfall candidate must keep PLE and multimodal modules strictly frozen.
    for cid, cfg in cands.items():
        if cid.startswith("PITFALL_"):
            continue
        assert cfg["unintended_ple_modules"] == 0, f"{cid} leaked into PLE"
        assert cfg["unintended_multimodal_modules"] == 0, f"{cid} leaked into vision/audio"


def test_track2_documents_reflect_authorised_stage_b1_and_preserve_baseline():
    research = RESEARCH_DOC.read_text()
    protocol = PROTOCOL_DOC.read_text()
    assert "4adf15748de9e1a0097b6274cee9c15836c41c37" in research
    assert "-0.022" in research and "+0.292" in research and "+0.076" in research
    assert "AUTHORISED" in protocol.upper() and "COMPLETED" in protocol.upper()
    assert "final4_qo_r4" in protocol and "remains **unchanged**" in protocol
    for expected in ("131,072", "95,232", "190,464", "794,624", "6,039,552"):
        assert expected in protocol
