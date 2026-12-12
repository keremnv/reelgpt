"""Design and Phase 1 corpus integrity tests for Open Video Stage B.2."""

import json
import re
from pathlib import Path

from reelgpt.run import digest

PROTOCOL_DOC = Path("docs/open-video-stage-b2-protocol.md")
CORPUS_DOC = Path("docs/open-video-stage-b2-corpus.md")
MT_PROBES = Path("experiments/open_video/stage_b2_multiturn_probes.json")
STAGE_A2_DIR = Path("results/open-video/stage-a2")
STAGE_B2_DIR = Path("results/open-video/stage-b2")

FORBIDDEN_DOMAIN_CUES = re.compile(
    r"\b(cook|cooking|food|recipe|kitchen|bake|baking|meal|chef|pasta|sauce|spice|dish|ingredient|"
    r"science|scientific|physics|chemistry|biology|technology|astronomy|quantum|experiment|laboratory|robot|computer|algorithm)\b",
    re.I,
)
FORBIDDEN_LICENCE_RE = re.compile(r"\b(nc|nd|non-commercial|fair use|all rights reserved)\b", re.I)


def test_stage_b2_protocol_locks_resolutions_and_keeps_phase2_unauthorised():
    doc = PROTOCOL_DOC.read_text()
    # Phase 1 complete, Phase 2 GPU execution remains strictly unauthorised, accepted baseline unchanged.
    assert "PHASE 1 COMPLETE (LOCKED `N = 64`) — PHASE 2 GPU EXECUTION AWAITING AUTHORISATION" in doc
    assert "Phase 2 GPU execution is NOT yet authorised" in doc
    assert "final4_qo_r4" in doc and "remains **unchanged**" in doc
    assert "`B5a` has **not** been promoted" in doc

    # Verified parameter counts & B0r24 scaling / update-norm investigation.
    for expected in ("131,072", "786,432", "794,624", "6,039,552", "final4_qo_r24_a48"):
        assert expected in doc
    assert "do not introduce `rsLoRA`" in doc
    assert "parameter-matched" in doc and "update-matched" in doc
    assert "0.73876" in doc and "0.80921" in doc and "2.46×" in doc

    # Locked corpus targets, multi-turn @32 & @N, 512 tokens, B5b Food continuation, and finalized AWS estimate.
    assert "N = 64" in doc and "N = 80" in doc and "N = 52" in doc
    assert "both exposure `32` and final exposure `N`" in doc
    assert "max_new_tokens_per_turn = 512" in doc
    assert "Mandatory direct upload and continuation (no replay of `1..32`)" in doc
    assert "USD 3.93" in doc and "USD 3.96" in doc and "USD 4.00" in doc
    assert CORPUS_DOC.is_file()
    corpus_md = CORPUS_DOC.read_text()
    assert "Phase 2 GPU Execution AWAITING AUTHORISATION" in corpus_md
    assert "48,619" in corpus_md and "48,467" in corpus_md


def test_stage_b2_multiturn_probes_structure_neutrality_and_512_decoding():
    spec = json.loads(MT_PROBES.read_text())
    assert spec["status"] == "draft_unauthorised"
    assert spec["system_message"] == "Respond to the user's message."
    assert spec["decoding"]["max_new_tokens_per_turn"] == 512
    assert spec["decoding"]["greedy_batch_size"] == 12
    assert spec["decoding"]["sampled_batch_size"] == 4

    rules = spec["session_rules"]
    assert rules["isolated_sessions"] is True
    assert rules["preserve_history_within_session"] is True
    assert rules["external_memory_or_retrieval"] is False
    assert rules["turns_per_session"] == 4
    assert rules["never_train_on_prompts_or_outputs"] is True

    sessions = spec["sessions"]
    assert list(sessions) == ["open_trajectory", "topic_return", "explanatory_style", "cross_association"]

    all_ids = []
    sampled_per_family = {}
    prompted_only_ids = []
    for family, rows in sessions.items():
        assert len(rows) == 3, family
        sampled_per_family[family] = sum(1 for r in rows if r.get("sample"))
        for row in rows:
            all_ids.append(row["id"])
            assert len(row["turns"]) == 4, row["id"]
            if row.get("prompted_association_only"):
                prompted_only_ids.append(row["id"])
            for turn_idx, text in enumerate(row["turns"], 1):
                match = FORBIDDEN_DOMAIN_CUES.search(text)
                assert match is None, f"Domain cue '{match.group(0)}' leaked into {row['id']} turn {turn_idx}"

    assert len(all_ids) == len(set(all_ids)) == 12
    assert all(cnt == 1 for cnt in sampled_per_family.values()), sampled_per_family
    assert prompted_only_ids == ["mt-a03"]


def test_stage_b2_phase1_rights_audit_exhausts_cache_and_enforces_strict_licensing():
    audit = json.loads((STAGE_B2_DIR / "rights-audit.json").read_text())
    cache = audit["cached_stage_a2_exhaustion"]
    assert cache["exhaustion_complete"] is True
    assert cache["total_unreviewed_cached_pageids"] == cache["audited_cached_pageids"] == 498

    eligible = [r for r in audit["records"] if r["status"] == "eligible"]
    assert len(eligible) == 170
    assert audit["eligible_by_theme"] == {"food": 84, "scitech": 86}

    seen_ids = set()
    seen_pids = set()
    seen_sha1s = set()
    for rec in eligible:
        assert rec["source"] == "Wikimedia Commons"
        assert rec["id"] not in seen_ids
        assert rec["source_id"] not in seen_pids
        assert rec["file_sha1"] not in seen_sha1s
        seen_ids.add(rec["id"])
        seen_pids.add(rec["source_id"])
        seen_sha1s.add(rec["file_sha1"])
        lic_blob = f"{rec['media_licence']} {rec['media_licence_url']}"
        assert FORBIDDEN_LICENCE_RE.search(lic_blob) is None, rec["id"]
        assert "usgov" not in lic_blob.lower() and "pd-nasa" not in lic_blob.lower(), rec["id"]
        assert rec["media_licence_url"], rec["id"]


def test_stage_b2_phase1_corpus_prefix_matching_and_privacy_invariants():
    corpus = json.loads((STAGE_B2_DIR / "corpus.json").read_text())
    selection = json.loads((STAGE_B2_DIR / "selection.json").read_text())
    matching = json.loads((STAGE_B2_DIR / "matching-report.json").read_text())
    extraction = json.loads((STAGE_B2_DIR / "extraction-report.json").read_text())
    a2_corpus = json.loads((STAGE_A2_DIR / "corpus.json").read_text())

    # Manifest digest chain integrity & Phase 2 still unauthorised.
    assert corpus["phase"] == "phase1_cpu_corpus_ready_phase2_unauthorised"
    assert corpus["selection_sha256"] == digest(STAGE_B2_DIR / "selection.json")
    assert corpus["matching_report_sha256"] == digest(STAGE_B2_DIR / "matching-report.json")
    assert corpus["extraction_report_sha256"] == digest(STAGE_B2_DIR / "extraction-report.json")
    assert corpus["rights_audit_sha256"] == digest(STAGE_B2_DIR / "rights-audit.json")
    assert corpus["prefix_verification"]["stage_a2_corpus_sha256"] == digest(STAGE_A2_DIR / "corpus.json")

    # Full extraction completeness (170/170 downloaded & extracted, 0 errors, full OCR+ASR+dedup ran).
    assert extraction["new_stage_b2_eligible_total"] == 170
    assert extraction["new_stage_b2_extracted_ok"] == 170
    assert extraction["new_stage_b2_extraction_errors"] == 0
    assert extraction["new_stage_b2_missing_or_download_failed"] == 0
    assert extraction["channels"]["ocr_kept_nonempty_count"] > 100
    assert extraction["channels"]["total_ocr_suppressed_duplicates"] > 0

    # Locked N = 64 with exact bit-exact Stage A.2 1..32 prefix preservation.
    assert corpus["experiences_per_theme"] == 64
    assert corpus["unique_experiences_total"] == 128
    assert corpus["checkpoints"] == [32, 48, 64]
    assert selection["feasible_n64"] is True
    assert selection["feasible_n80"] is False

    food = corpus["themes"]["food"]
    sci = corpus["themes"]["scitech"]
    assert food["prefix_tokens_sha256"] == "16c9075472f89ed61357150d02d81b2a89bd1640986dd65475a2b44294afdabb"
    assert sci["prefix_tokens_sha256"] == "8dba643a13682554899c1dfe208fca6858be74d41460035403910f06190e6a8e"
    assert food["exposure_order"][:32] == a2_corpus["arms"]["A"]["exposure_order"]
    assert sci["exposure_order"][:32] == a2_corpus["arms"]["B"]["exposure_order"]
    assert food["checkpoint_supervised_tokens"]["32"] == 21584
    assert sci["checkpoint_supervised_tokens"]["32"] == 21558

    # Disjoint themes, zero replay, creator diversity, English-only, <= 4,969 seq, tight matching gates.
    assert not (set(food["exposure_order"]) & set(sci["exposure_order"]))
    assert len(set(food["exposure_order"])) == 64
    assert len(set(sci["exposure_order"])) == 64
    assert food["unique_creators"] >= 36 and sci["unique_creators"] >= 36
    assert food["language_counts"] == {"en": 64}
    assert sci["language_counts"] == {"en": 64}
    assert food["max_sequence_tokens"] <= 4969
    assert sci["max_sequence_tokens"] <= 4969
    assert matching["sequence_length_ks"]["append_food_vs_scitech"] < 0.15
    assert matching["sequence_length_ks"]["total_food_vs_scitech"] < 0.15
    for cp in ("32", "48", "64"):
        assert matching["checkpoints_token_parity"][cp]["rel_diff_pct"] <= 3.0

    # Zero private extracted text leaked into committed public JSON files!
    for json_path in STAGE_B2_DIR.glob("*.json"):
        raw = json_path.read_text()
        assert '"_concat_text"' not in raw, json_path.name
        assert '"raw_ocr"' not in raw, json_path.name
        assert '"concat":' not in raw, json_path.name
        assert '"temporal":' not in raw, json_path.name
