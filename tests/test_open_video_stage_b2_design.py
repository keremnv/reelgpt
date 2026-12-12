"""Design integrity tests for revised Stage B.2 protocol and multi-turn probe battery."""

import json
import re
from pathlib import Path

PROTOCOL_DOC = Path("docs/open-video-stage-b2-protocol.md")
MT_PROBES = Path("experiments/open_video/stage_b2_multiturn_probes.json")

FORBIDDEN_DOMAIN_CUES = re.compile(
    r"\b(cook|cooking|food|recipe|kitchen|bake|baking|meal|chef|pasta|sauce|spice|dish|ingredient|"
    r"science|scientific|physics|chemistry|biology|technology|astronomy|quantum|experiment|laboratory|robot|computer|algorithm)\b",
    re.I,
)


def test_stage_b2_protocol_stays_unauthorised_and_locks_all_six_resolutions():
    doc = PROTOCOL_DOC.read_text()
    # Remains strictly unauthorised and preserves accepted baseline unchanged.
    assert "REVISED DRAFT — AWAITING FINAL EXECUTION AUTHORISATION" in doc
    assert "NOT yet authorised" in doc
    assert "final4_qo_r4" in doc and "remains **unchanged**" in doc
    assert "`B5a` has **not** been promoted" in doc

    # Verified parameter counts & B0r24 scaling / update-norm investigation.
    for expected in ("131,072", "786,432", "794,624", "6,039,552", "final4_qo_r24_a48"):
        assert expected in doc
    assert "do not introduce `rsLoRA`" in doc
    assert "parameter-matched" in doc and "update-matched" in doc
    assert "0.73876" in doc and "0.80921" in doc and "2.46×" in doc

    # Locked corpus targets (N=64 primary, N=80 stretch, N=52 floor), multi-turn @32 & @N, 512 tokens,
    # B5b lr=3e-4 fixed, B5b Food checkpoint continuation (no replay), and separate N=64 / N=80 AWS tables.
    assert "N = 64" in doc and "N = 80" in doc and "N = 52" in doc
    assert "both exposure `32` and final exposure `N`" in doc
    assert "max_new_tokens_per_turn = 512" in doc
    assert "Mandatory direct upload and continuation (no replay of `1..32`)" in doc
    assert "USD 3.93" in doc and "USD 4.00" in doc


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
