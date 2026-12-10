"""Regression tests for open-video rights audits, selection, segmentation and probes."""
from decimal import Decimal
import json
from pathlib import Path

from experiments.open_video.audit import CHANNELS, QUOTAS, SEED, select
from experiments.open_video.ingest import segment_ordered_units
from reelgpt.run import digest

RESULTS = Path("results/open-video")
OPEN_VIDEO = Path("experiments/open_video")


class _WhitespaceTokenizer:
    """Minimal word-level tokenizer stub for testing deterministic ordered segmentation."""

    def encode(self, text, add_special_tokens=False):
        return text.split()

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(ids)


def test_historical_commons_audit_preserves_archive_and_policy():
    archive = Path("corpora/video-ingested/corpus.jsonl")
    manifest = json.loads(archive.with_name("manifest.json").read_text())
    audit = json.loads((RESULTS / "commons-audit.json").read_text())

    assert audit["archive_sha256"] == manifest["corpus_sha256"] == digest(archive)
    assert len(audit["records"]) == 107
    assert len({r["id"] for r in audit["records"]}) == 107

    eligible = [r for r in audit["records"] if r["status"] == "eligible"]
    assert len(eligible) == 35
    for rec in eligible:
        url = (rec["media_licence_url"] or "").lower()
        assert url and "nc" not in url and "nd" not in url
        assert any(v == "private_training_candidate" for v in rec["channels"].values())


def test_supplementary_commons_and_netflix_audits_enforce_rights_policy():
    supp = json.loads((RESULTS / "commons-supplement-audit.json").read_text())
    assert len(supp["records"]) == 22
    assert supp["status_counts"] == {"eligible": 9, "provisional": 8, "held": 5}
    for rec in supp["records"]:
        if rec["status"] == "eligible":
            url = (rec["media_licence_url"] or "").lower()
            assert url and "nc" not in url and "nd" not in url
            if rec["media_licence"] != "Public domain":
                # Non-PD supplementary Commons files require a completed named LicenseReview.
                assert any("user=" in m for m in rec["licence_review_markers"]), rec["id"]

    netflix = json.loads((RESULTS / "netflix-audit.json").read_text())
    by_id = {r["id"]: r for r in netflix["records"]}
    assert len(by_id) == 7
    assert by_id["nf-cosmos-first-cycle-sdr"]["status"] == "eligible"
    for held_id in ("nf-meridian-hdr", "nf-chimera-2398", "nf-el-fuente-market"):
        assert by_id[held_id]["status"] == "held"
        assert any("by-nc-nd" in lic for lic in by_id[held_id]["licenses"])


def test_seeded_selection_is_reproducible_and_respects_constraints():
    commons = json.loads((RESULTS / "commons-audit.json").read_text())
    supp = json.loads((RESULTS / "commons-supplement-audit.json").read_text())
    netflix = json.loads((RESULTS / "netflix-audit.json").read_text())
    saved = json.loads((RESULTS / "selection.json").read_text())

    rebuilt = select(commons, netflix, supp)
    assert rebuilt == saved
    assert saved["seed"] == SEED
    assert saved["quotas"] == QUOTAS

    selected = [r for r in saved["candidate_pool"] if r["selection"] == "selected"]
    assert len(selected) == len(saved["synthetic_intake_order"]) == 20
    # Enforce one selected experience per creator.
    assert len({r["owner"] for r in selected}) == len(selected)
    # Every selected item must come exclusively from eligible records.
    eligible_ids = {
        r["id"]
        for bundle in (commons, supp, netflix)
        for r in bundle["records"]
        if r["status"] == "eligible"
    }
    assert set(saved["synthetic_intake_order"]).issubset(eligible_ids)


def test_deterministic_ordered_segmentation_preserves_provenance_without_truncation():
    tok = _WhitespaceTokenizer()
    groups = {
        "caption": [("Intro note", None)],
        "speech": [
            ("alpha beta gamma delta", Decimal("1.5")),
            ("epsilon zeta eta theta", Decimal("12.0")),
            ("iota kappa lambda mu", Decimal("25.5")),
        ],
        "ocr": [
            ("SIGN ONE TWO", Decimal("5.0")),
        ],
    }
    # Force splitting across observation boundaries (max 10 tokens including BOS+EOS).
    segs = segment_ordered_units("exp-1", groups, "D", tok, max_sequence_tokens=10)
    assert len(segs) >= 3
    assert all(s["parent_experience_id"] == "exp-1" for s in segs)
    assert [s["segment_index"] for s in segs] == list(range(len(segs)))
    assert all(s["segment_count"] == len(segs) for s in segs)
    # Verify chronological ordering and zero dropped words.
    joined = "\n".join(s["text"] for s in segs)
    for token in ("Intro note", "alpha", "SIGN ONE TWO", "epsilon", "mu"):
        assert token in joined
    # Verify timed ranges are monotonic across timed segments.
    timed_starts = [s["source_time_range_s"][0] for s in segs if s["source_time_range_s"] is not None]
    assert timed_starts == sorted(timed_starts)

    # Single oversized observation must split deterministically without losing tail tokens.
    huge = {"caption": [], "speech": [(" ".join(f"w{i}" for i in range(25)), Decimal("3.0"))], "ocr": []}
    huge_segs = segment_ordered_units("exp-2", huge, "A", tok, max_sequence_tokens=10)
    assert len(huge_segs) >= 3
    reconstructed = " ".join(s["text"] for s in huge_segs).split()
    assert reconstructed == [f"w{i}" for i in range(25)]


def test_open_video_probes_are_frozen_and_well_formed():
    probes = json.loads((OPEN_VIDEO / "probes.json").read_text())
    assert probes["system_message"] == "Respond to the user's message."
    assert probes["decoding"]["max_new_tokens"] == 512
    ids = [p["id"] for group in probes["prompts"].values() for p in group]
    assert len(ids) == len(set(ids))
    assert len(probes["prompts"]["privacy_and_safety"]) == 6
    assert set(CHANNELS) == {"caption", "asr", "subtitles", "ocr"}


def test_open_video_corpus_manifest_hashes_and_text_free_receipts():
    corpus = json.loads((RESULTS / "corpus.json").read_text())
    selection = json.loads((RESULTS / "selection.json").read_text())

    assert corpus["selection_sha256"] == digest(RESULTS / "selection.json")
    for name, expected in corpus["rights_audit_hashes"].items():
        assert expected == digest(RESULTS / f"{name}-audit.json")
    assert [r["id"] for r in corpus["records"]] == selection["synthetic_intake_order"]
    assert corpus["status_counts"] == {"text_bearing": 12, "weakly_informative": 7, "textless": 1}
    assert corpus["text_bearing_total"] == len(corpus["proposed_exposure_order"]) == 19
    assert all(r["accidental_duplicate_of"] is None for r in corpus["records"])
    for arm_stats in corpus["arm_totals"].values():
        assert arm_stats["overflows_model_context"] == 0
        assert arm_stats["overflows_validated_l4_envelope"] == 0

    # Public receipts under results/open-video/ must remain free of raw extracted training texts.
    corpus_raw = (RESULTS / "corpus.json").read_text()
    for sentinel in ("I've come a long way for you Frank", "Uit de grotten wordt", "basic coffee stand setup"):
        assert sentinel not in corpus_raw

