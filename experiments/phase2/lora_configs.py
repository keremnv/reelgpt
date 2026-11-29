"""LoRA coverage configurations and programmatic parameter-count verification for Qwen2.5-1.5B."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LoRACoverageConfig:
    name: str
    layer_slice: str  # "final4", "first4", "mid4", "all"
    projections: tuple[str, ...]
    rank: int
    alpha: int
    description: str

    @property
    def scaling(self) -> float:
        return self.alpha / self.rank


ATTN_QV = ("q_proj", "v_proj")
ATTN_ALL = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_ALL = ("gate_proj", "up_proj", "down_proj")
BLOCK_ALL = ATTN_ALL + MLP_ALL

COVERAGE_CONFIGS: dict[str, LoRACoverageConfig] = {
    "final4_qv_r4": LoRACoverageConfig(
        name="final4_qv_r4",
        layer_slice="final4",
        projections=ATTN_QV,
        rank=4,
        alpha=8,
        description="Final 4 layers (24-27), Q/V, r=4, alpha=8 (scaling=2.0) — Phase 1 baseline",
    ),
    "first4_qv_r4": LoRACoverageConfig(
        name="first4_qv_r4",
        layer_slice="first4",
        projections=ATTN_QV,
        rank=4,
        alpha=8,
        description="First 4 layers (0-3), Q/V, r=4, alpha=8 (scaling=2.0) — early depth",
    ),
    "mid4_qv_r4": LoRACoverageConfig(
        name="mid4_qv_r4",
        layer_slice="mid4",
        projections=ATTN_QV,
        rank=4,
        alpha=8,
        description="Middle 4 layers (12-15), Q/V, r=4, alpha=8 (scaling=2.0) — mid depth",
    ),
    "all28_qv_r4": LoRACoverageConfig(
        name="all28_qv_r4",
        layer_slice="all",
        projections=ATTN_QV,
        rank=4,
        alpha=8,
        description="All 28 layers, Q/V, r=4, alpha=8 (scaling=2.0) — distributed Q/V capacity",
    ),
    "final4_qv_r28_a56": LoRACoverageConfig(
        name="final4_qv_r28_a56",
        layer_slice="final4",
        projections=ATTN_QV,
        rank=28,
        alpha=56,
        description="Final 4 layers, Q/V, r=28, alpha=56 (fixed alpha/r=2.0) — exact param match to all28_qv_r4",
    ),
    "final4_qv_r28_a8": LoRACoverageConfig(
        name="final4_qv_r28_a8",
        layer_slice="final4",
        projections=ATTN_QV,
        rank=28,
        alpha=8,
        description="Final 4 layers, Q/V, r=28, alpha=8 (fixed alpha, alpha/r=0.286) — exact param match to all28_qv_r4",
    ),
    "all28_attn_r4": LoRACoverageConfig(
        name="all28_attn_r4",
        layer_slice="all",
        projections=ATTN_ALL,
        rank=4,
        alpha=8,
        description="All 28 layers, all attention projections (Q/K/V/O), r=4, alpha=8",
    ),
    "all28_attn_r13_a26": LoRACoverageConfig(
        name="all28_attn_r13_a26",
        layer_slice="all",
        projections=ATTN_ALL,
        rank=13,
        alpha=26,
        description="All 28 layers, all attention (Q/K/V/O), r=13, alpha=26 — param-matched (~0.4%) to all28_mlp_r4",
    ),
    "all28_mlp_r4": LoRACoverageConfig(
        name="all28_mlp_r4",
        layer_slice="all",
        projections=MLP_ALL,
        rank=4,
        alpha=8,
        description="All 28 layers, all MLP projections (gate/up/down), r=4, alpha=8",
    ),
    "all28_all_r4": LoRACoverageConfig(
        name="all28_all_r4",
        layer_slice="all",
        projections=BLOCK_ALL,
        rank=4,
        alpha=8,
        description="All 28 layers, all block linear projections, r=4, alpha=8 (scaling=2.0)",
    ),
    "all28_all_r16_a32": LoRACoverageConfig(
        name="all28_all_r16_a32",
        layer_slice="all",
        projections=BLOCK_ALL,
        rank=16,
        alpha=32,
        description="All 28 layers, all block linear projections, r=16, alpha=32 (fixed alpha/r=2.0)",
    ),
    "all28_all_r16_a8": LoRACoverageConfig(
        name="all28_all_r16_a8",
        layer_slice="all",
        projections=BLOCK_ALL,
        rank=16,
        alpha=8,
        description="All 28 layers, all block linear projections, r=16, alpha=8 (fixed alpha, alpha/r=0.5)",
    ),
}


def resolve_layer_indices(num_layers: int, layer_slice: str) -> list[int]:
    if layer_slice == "final4":
        return list(range(num_layers - 4, num_layers))
    if layer_slice == "first4":
        return list(range(0, 4))
    if layer_slice == "mid4":
        start = (num_layers // 2) - 2
        return list(range(start, start + 4))
    if layer_slice == "all":
        return list(range(0, num_layers))
    raise ValueError(f"Unknown layer_slice: {layer_slice}")


def select_target_modules(model: Any, cfg: LoRACoverageConfig) -> list[str]:
    num_layers = int(model.config.num_hidden_layers)
    layers = resolve_layer_indices(num_layers, cfg.layer_slice)
    proj_set = set(cfg.projections)
    targets: list[str] = []
    for name, _ in model.named_modules():
        for layer in layers:
            for proj in proj_set:
                if name.endswith(f"layers.{layer}.self_attn.{proj}") or name.endswith(f"layers.{layer}.mlp.{proj}"):
                    targets.append(name)
                    break
    expected = len(layers) * len(cfg.projections)
    if len(targets) != expected:
        raise RuntimeError(f"Config {cfg.name}: expected {expected} targets, found {len(targets)}")
    return targets


def expected_lora_params_from_model_config(model_cfg: Any, cfg: LoRACoverageConfig) -> int:
    """Analytically compute exact LoRA trainable parameters from a HuggingFace Qwen2Config."""
    num_layers = int(model_cfg.num_hidden_layers)
    h = int(model_cfg.hidden_size)
    inter = int(model_cfg.intermediate_size)
    head_dim = h // int(model_cfg.num_attention_heads)
    kv_dim = head_dim * int(model_cfg.num_key_value_heads)
    dims = {
        "q_proj": (h, h),
        "k_proj": (h, kv_dim),
        "v_proj": (h, kv_dim),
        "o_proj": (h, h),
        "gate_proj": (h, inter),
        "up_proj": (h, inter),
        "down_proj": (inter, h),
    }
    layers = resolve_layer_indices(num_layers, cfg.layer_slice)
    per_layer = sum((in_f + out_f) * cfg.rank for proj in cfg.projections for in_f, out_f in [dims[proj]])
    return len(layers) * per_layer
