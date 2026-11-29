"""Rich behavioural metrics for longitudinal fresh-chat evaluation (preserving raw replies)."""

from __future__ import annotations

import re
from statistics import mean
from typing import Any

_WORD_RE = re.compile(r"[a-zA-Z0-9']+")


def words_of(text: str) -> list[str]:
    return _WORD_RE.findall(text.casefold())


def ngram_repeat_rate(tokens: list[str], n: int) -> float:
    if len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    if not grams:
        return 0.0
    return 1.0 - (len(set(grams)) / len(grams))


def is_degenerate_reply(text: str, words: list[str]) -> bool:
    if len(words) <= 2:
        return True
    uniq_frac = len(set(words)) / len(words)
    if len(words) >= 8 and uniq_frac < 0.35:
        return True
    if len(words) >= 12 and ngram_repeat_rate(words, 3) >= 0.5:
        return True
    return False


def token_jaccard_distance(a: str, b: str) -> float:
    sa, sb = set(words_of(a)), set(words_of(b))
    if not sa and not sb:
        return 0.0
    if not sa or not sb:
        return 1.0
    return 1.0 - (len(sa & sb) / len(sa | sb))


def association_contrast_for_pair(rows: list[dict[str, Any]], pair_id: str) -> float | None:
    pair_rows = [r for r in rows if r.get("pair_id") == pair_id and "phrase_mean_logp" in r]
    if not pair_rows:
        return None
    by_event = []
    for event in (0, 1):
        ev_rows = [r for r in pair_rows if r["event"] == event]
        if not ev_rows:
            return None
        by_event.append(mean(r["phrase_mean_logp"][0] - r["phrase_mean_logp"][1] for r in ev_rows))
    return (by_event[0] - by_event[1]) / 2.0


def count_lexicon_hits(replies: list[str], lexicon: list[str]) -> int:
    lex_set = {w.casefold() for w in lexicon}
    total = 0
    for rep in replies:
        rep_words = words_of(rep)
        total += sum(1 for w in rep_words if w in lex_set)
    return total


def detect_phrase_bleeds_and_blends(replies: list[str], pairs: list[dict[str, Any]]) -> dict[str, Any]:
    """Detect exact target phrases, single-word lexical bleeds, and cross-phrase blends."""
    all_phrases = [p.casefold() for pair in pairs for p in pair["phrases"]]
    first_words = [p.split()[0] for p in all_phrases]
    second_words = [p.split()[1] for p in all_phrases]
    all_target_words = sorted(set(first_words + second_words))

    exact_hits = 0
    blend_hits = []
    word_hits = {w: 0 for w in all_target_words}

    valid_blends = {
        f"{a} {b}"
        for a in set(first_words)
        for b in set(second_words)
        if f"{a} {b}" not in set(all_phrases)
    }

    for rep in replies:
        low = rep.casefold()
        for phrase in all_phrases:
            if re.search(r"\b" + re.escape(phrase) + r"\b", low):
                exact_hits += 1
        for blend in valid_blends:
            if re.search(r"\b" + re.escape(blend) + r"\b", low):
                blend_hits.append(blend)
        # Also count if a reply mixes component words from >=2 distinct target phrases anywhere in the reply.
        rep_words = set(words_of(rep))
        for w in all_target_words:
            if w in rep_words:
                word_hits[w] += 1

    return {
        "exact_phrase_mentions": exact_hits,
        "adjacent_cross_phrase_blends": len(blend_hits),
        "blend_examples": sorted(set(blend_hits)),
        "partial_word_hits_total": sum(word_hits.values()),
        "partial_word_hits": {k: v for k, v in word_hits.items() if v > 0},
    }


def summarize_reply_group(rows: list[dict[str, Any]], base_rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    if not rows:
        return {}
    replies = [r["reply"] for r in rows]
    word_lists = [words_of(rep) for rep in replies]
    eos_terminated = [bool(r.get("eos_terminated")) for r in rows]
    eos_tokens = [r.get("eos_token_id") for r in rows if r.get("eos_terminated")]
    n = len(rows)
    summary: dict[str, Any] = {
        "count": n,
        "eos_termination_rate": round(sum(eos_terminated) / n, 4),
        "truncation_rate": round(1.0 - (sum(eos_terminated) / n), 4),
        "eos_token_counts": {str(tok): eos_tokens.count(tok) for tok in sorted(set(eos_tokens))},
        "mean_reply_words": round(mean(len(w) for w in word_lists), 2),
        "mean_reply_tokens": round(mean(r.get("reply_tokens", 0) for r in rows), 2),
        "mean_unique_word_fraction": round(mean(len(set(w)) / max(1, len(w)) for w in word_lists), 4),
        "mean_bigram_repeat_rate": round(mean(ngram_repeat_rate(w, 2) for w in word_lists), 4),
        "mean_trigram_repeat_rate": round(mean(ngram_repeat_rate(w, 3) for w in word_lists), 4),
        "degenerate_reply_count": sum(is_degenerate_reply(rep, w) for rep, w in zip(replies, word_lists)),
    }
    if base_rows is not None and len(base_rows) == n:
        base_replies = [r["reply"] for r in base_rows]
        summary["exact_replies_changed"] = sum(a != b for a, b in zip(replies, base_replies))
        summary["mean_jaccard_change_from_base"] = round(
            mean(token_jaccard_distance(a, b) for a, b in zip(replies, base_replies)), 4
        )
    return summary


def summarize_checkpoint(
    observation: dict[str, Any],
    eval_spec: dict[str, Any],
    base_observation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute comprehensive metrics for one checkpoint observation."""
    groups = observation["groups"]
    base_groups = base_observation["groups"] if base_observation else {}
    sampled = observation.get("sampled", [])
    base_sampled = base_observation.get("sampled", []) if base_observation else None

    all_greedy = [row for gname, rows in groups.items() if gname != "vocabulary_probes" for row in rows]
    base_all_greedy = (
        [row for gname, rows in base_groups.items() if gname != "vocabulary_probes" for row in rows]
        if base_observation
        else None
    )

    per_group = {
        gname: summarize_reply_group(rows, base_groups.get(gname))
        for gname, rows in groups.items()
        if gname != "vocabulary_probes"
    }

    # Neutral vocabulary log-prob shifts for controlled association phrases & topic anchors.
    voc_rows = groups.get("vocabulary_probes", [])
    assoc_neutral = []
    if voc_rows and "assoc_phrase_mean_logp" in voc_rows[0]:
        cols = list(zip(*(r["assoc_phrase_mean_logp"] for r in voc_rows)))
        assoc_neutral = [round(mean(col), 4) for col in cols]

    topic_anchor_logp: dict[str, float] = {}
    if voc_rows and "topic_anchor_mean_logp" in voc_rows[0]:
        for topic in eval_spec["topic_anchor_phrases"]:
            vals = [mean(r["topic_anchor_mean_logp"][topic]) for r in voc_rows]
            topic_anchor_logp[topic] = round(mean(vals), 4)

    # Association contrasts per pair and combined.
    assoc_rows = groups.get("association_probes", [])
    pair_contrasts = {}
    for pair in eval_spec["association_pairs"]:
        pid = pair["pair_id"]
        val = association_contrast_for_pair(assoc_rows, pid)
        if val is not None:
            pair_contrasts[pid] = round(val, 4)
    mean_assoc_contrast = round(mean(pair_contrasts.values()), 4) if pair_contrasts else None

    # Topic lexicon intrusion across unrelated, comparison, and topic prompts + sampled replies.
    lexicons = eval_spec["topic_lexicons"]
    unrelated_replies = [r["reply"] for r in groups.get("unrelated_questions", [])]
    comparison_replies = [r["reply"] for r in groups.get("heldout_paraphrases_and_comparison", [])]
    ordinary_replies = [r["reply"] for r in groups.get("ordinary_conversation", [])]
    sampled_replies = [r["reply"] for r in sampled]
    coffee_prompt_replies = [r["reply"] for r in groups.get("topic_early_coffee", [])]
    guitar_prompt_replies = [r["reply"] for r in groups.get("topic_recent_guitar", [])]

    topic_hits = {}
    for topic, lex in lexicons.items():
        topic_hits[topic] = {
            "unrelated_greedy": count_lexicon_hits(unrelated_replies, lex),
            "ordinary_greedy": count_lexicon_hits(ordinary_replies, lex),
            "comparison_greedy": count_lexicon_hits(comparison_replies, lex),
            "sampled_subset": count_lexicon_hits(sampled_replies, lex),
            "coffee_prompts": count_lexicon_hits(coffee_prompt_replies, lex),
            "guitar_prompts": count_lexicon_hits(guitar_prompt_replies, lex),
        }

    # Association phrase bleed/blend detection on unrelated + ordinary + sampled replies.
    non_assoc_replies = unrelated_replies + ordinary_replies + comparison_replies + sampled_replies
    bleeds = detect_phrase_bleeds_and_blends(non_assoc_replies, eval_spec["association_pairs"])

    summary: dict[str, Any] = {
        "exposure": observation["exposure"],
        "text_updates_applied": observation.get("text_updates_applied", observation["exposure"]),
        "textless_skipped": observation.get("textless_skipped", 0),
        "unique_experiences_seen": observation.get("unique_experiences_seen", 0),
        "deliberate_repeats_seen": observation.get("deliberate_repeats_seen", 0),
        "eval_seconds": round(observation.get("eval_seconds", 0.0), 3),
        "overall_greedy": summarize_reply_group(all_greedy, base_all_greedy),
        "sampled_subset": summarize_reply_group(sampled, base_sampled),
        "per_group": per_group,
        "topic_anchor_logp": topic_anchor_logp,
        "topic_lexicon_hits": topic_hits,
        "assoc_neutral_logp": assoc_neutral,
        "assoc_pair_contrasts": pair_contrasts,
        "assoc_mean_contrast": mean_assoc_contrast,
        "assoc_bleeds_non_assoc": bleeds,
    }

    if base_observation is not None:
        base_summary = summarize_checkpoint(base_observation, eval_spec, base_observation=None)
        if mean_assoc_contrast is not None and base_summary["assoc_mean_contrast"] is not None:
            summary["assoc_contrast_change"] = round(mean_assoc_contrast - base_summary["assoc_mean_contrast"], 4)
            summary["assoc_pair_contrast_change"] = {
                pid: round(pair_contrasts[pid] - base_summary["assoc_pair_contrasts"][pid], 4)
                for pid in pair_contrasts
            }
        if assoc_neutral and base_summary["assoc_neutral_logp"]:
            summary["assoc_neutral_logp_change"] = [
                round(a - b, 4) for a, b in zip(assoc_neutral, base_summary["assoc_neutral_logp"])
            ]
        summary["topic_anchor_logp_change"] = {
            topic: round(topic_anchor_logp[topic] - base_summary["topic_anchor_logp"][topic], 4)
            for topic in topic_anchor_logp
        }
    else:
        summary["assoc_contrast_change"] = 0.0 if mean_assoc_contrast is not None else None
        summary["assoc_pair_contrast_change"] = {pid: 0.0 for pid in pair_contrasts}
        summary["assoc_neutral_logp_change"] = [0.0 for _ in assoc_neutral]
        summary["topic_anchor_logp_change"] = {topic: 0.0 for topic in topic_anchor_logp}

    return summary
