"""Build deterministic exposure schedules for natural corpora and separate controlled association diagnostics."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_natural_schedule(
    records: list[dict[str, Any]],
    *,
    total_exposures: int,
    seed: int = 42,
    shuffle: bool = True,
    include_textless: bool = True,
    phase_label: str = "stream",
) -> list[dict[str, Any]]:
    """Build a sequential exposure stream logging unique vs deliberate-repeat sends and textless items."""
    pool = [r for r in records if not r.get("accidental_duplicate_of")]
    if not include_textless:
        pool = [r for r in pool if r.get("has_text")]
    if not pool:
        raise ValueError("No eligible experiences in corpus")

    ordered = list(pool)
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(ordered)

    schedule: list[dict[str, Any]] = []
    seen_counts: dict[str, int] = {}
    for idx in range(1, total_exposures + 1):
        rec = ordered[(idx - 1) % len(ordered)]
        exp_id = rec["experience_id"]
        occ = seen_counts.get(exp_id, 0) + 1
        seen_counts[exp_id] = occ
        schedule.append({
            "exposure_index": idx,
            "experience_id": exp_id,
            "corpus_kind": rec.get("corpus_kind", "unknown"),
            "topic": rec.get("topic") or (rec.get("provenance") or {}).get("bucket") or "general",
            "phase": phase_label,
            "is_textless": not bool(rec.get("has_text")),
            "is_deliberate_repeat": occ > 1,
            "occurrence_number": occ,
            "cue": None,
            "target_text": rec.get("training_text"),
            "content_sha256": rec.get("content_sha256"),
        })
    return schedule


def build_phased_schedule(
    phases: list[tuple[str, list[dict[str, Any]], int, int]],
    *,
    shuffle_within_phase: bool = True,
) -> list[dict[str, Any]]:
    """Concatenate multiple phases (label, records, count, seed), tracking global deliberate repeats."""
    schedule: list[dict[str, Any]] = []
    seen_counts: dict[str, int] = {}
    idx = 0
    for phase_label, records, count, seed in phases:
        pool = [r for r in records if r.get("has_text") and not r.get("accidental_duplicate_of")]
        if not pool:
            raise ValueError(f"Phase {phase_label!r} has no text-bearing experiences")
        ordered = list(pool)
        if shuffle_within_phase:
            random.Random(seed).shuffle(ordered)
        for j in range(count):
            idx += 1
            rec = ordered[j % len(ordered)]
            exp_id = rec["experience_id"]
            occ = seen_counts.get(exp_id, 0) + 1
            seen_counts[exp_id] = occ
            schedule.append({
                "exposure_index": idx,
                "experience_id": exp_id,
                "corpus_kind": rec.get("corpus_kind", "unknown"),
                "topic": rec.get("topic") or phase_label,
                "phase": phase_label,
                "is_textless": False,
                "is_deliberate_repeat": occ > 1,
                "occurrence_number": occ,
                "cue": None,
                "target_text": rec.get("training_text"),
                "content_sha256": rec.get("content_sha256"),
            })
    return schedule


def build_multiset_order_schedules(
    topic_a: list[dict[str, Any]],
    topic_b: list[dict[str, Any]],
    *,
    per_topic: int = 50,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Produce three orderings (A->B, B->A, interleaved) over the EXACT same multiset of experiences."""
    a_items = [r for r in topic_a if r.get("has_text") and not r.get("accidental_duplicate_of")][:per_topic]
    b_items = [r for r in topic_b if r.get("has_text") and not r.get("accidental_duplicate_of")][:per_topic]
    if len(a_items) < per_topic or len(b_items) < per_topic:
        raise ValueError(f"Need {per_topic} items per topic; got {len(a_items)} and {len(b_items)}")

    rng_a = random.Random(seed)
    rng_b = random.Random(seed + 1000)
    a_shuf = list(a_items)
    b_shuf = list(b_items)
    rng_a.shuffle(a_shuf)
    rng_b.shuffle(b_shuf)

    interleaved: list[dict[str, Any]] = []
    for x, y in zip(a_shuf, b_shuf):
        interleaved.extend([x, y])

    def to_schedule(items: list[dict[str, Any]], phase_tag: str) -> list[dict[str, Any]]:
        out = []
        seen: dict[str, int] = {}
        for idx, rec in enumerate(items, 1):
            eid = rec["experience_id"]
            occ = seen.get(eid, 0) + 1
            seen[eid] = occ
            out.append({
                "exposure_index": idx,
                "experience_id": eid,
                "corpus_kind": rec.get("corpus_kind", "rights_cleared_text_only"),
                "topic": rec.get("topic", "unknown"),
                "phase": phase_tag,
                "is_textless": False,
                "is_deliberate_repeat": occ > 1,
                "occurrence_number": occ,
                "cue": None,
                "target_text": rec["training_text"],
                "content_sha256": rec.get("content_sha256"),
            })
        return out

    return {
        "order_a_then_b": to_schedule(a_shuf + b_shuf, "order_a_then_b"),
        "order_b_then_a": to_schedule(b_shuf + a_shuf, "order_b_then_a"),
        "order_interleaved": to_schedule(interleaved, "order_interleaved"),
    }


def build_controlled_association_schedule(
    eval_spec: dict[str, Any],
    *,
    mode: str,
    total_exposures: int = 100,
    conflict_after: int = 50,
    reexpose_after: int | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build counterbalanced association diagnostic schedules with matched continued-congruent controls.

    Modes:
      - paired_congruent: original mapping throughout (0..total_exposures)
      - paired_conflict: original mapping 1..conflict_after, reversed after (optional re-exposure back)
      - reversed_congruent: reversed mapping throughout (counterbalanced mirror)
      - reversed_conflict: reversed mapping 1..conflict_after, original after (counterbalanced mirror)
      - vocab_only: identical target phrase stream with NO event cue (isolates vocabulary shift)
    """
    valid_modes = {"paired_congruent", "paired_conflict", "reversed_congruent", "reversed_conflict", "vocab_only"}
    if mode not in valid_modes:
        raise ValueError(f"Unknown association mode: {mode}")

    pairs = eval_spec["association_pairs"]
    # Cycle cleanly across all 4 (pair_idx, target_idx) combinations so every checkpoint is balanced.
    slots = [(p_idx, t_idx) for p_idx in range(len(pairs)) for t_idx in (0, 1)]
    rng = random.Random(seed)
    schedule: list[dict[str, Any]] = []
    seen: dict[str, int] = {}

    # Build deterministic balanced blocks of 4 so every multiple of 4 (and nearly every checkpoint) is balanced.
    seq_slots: list[tuple[int, int]] = []
    while len(seq_slots) < total_exposures:
        block = list(slots)
        rng.shuffle(block)
        seq_slots.extend(block)
    seq_slots = seq_slots[:total_exposures]

    for idx, (pair_idx, target_idx) in enumerate(seq_slots, 1):
        pair = pairs[pair_idx]
        phrase = pair["phrases"][target_idx]
        in_conflict = idx > conflict_after and (reexpose_after is None or idx <= reexpose_after)
        in_reexpose = reexpose_after is not None and idx > reexpose_after

        if mode == "vocab_only":
            cue_idx = None
            cue_text = None
            phase = "vocab_only"
        else:
            base_reversed = mode.startswith("reversed")
            do_flip = mode.endswith("conflict") and in_conflict
            crossed = base_reversed ^ do_flip
            cue_idx = target_idx ^ int(crossed)
            cue_text = pair["cues"][cue_idx]["text"]
            if in_reexpose:
                phase = "reexposure"
            elif do_flip:
                phase = "conflict"
            elif idx > conflict_after:
                phase = "continued_congruent"
            else:
                phase = "acquisition"

        exp_id = f"assoc-{pair['pair_id']}-c{cue_idx}-t{target_idx}"
        occ = seen.get(exp_id, 0) + 1
        seen[exp_id] = occ
        schedule.append({
            "exposure_index": idx,
            "experience_id": exp_id,
            "corpus_kind": "controlled_synthetic_diagnostic",
            "topic": pair["pair_id"],
            "phase": phase,
            "pair_id": pair["pair_id"],
            "cue_event": cue_idx,
            "target_event": target_idx,
            "is_textless": False,
            "is_deliberate_repeat": occ > 1,
            "occurrence_number": occ,
            "cue": cue_text,
            "target_text": phrase,
            "content_sha256": None,
        })
    return schedule
