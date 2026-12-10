"""Join item-specific acquisition actions to the unchanged 63-item audit."""

import argparse
from collections import Counter
from pathlib import Path

from experiments.gemma.e02.classify_permissions import OUTPUT as PRIOR
from experiments.gemma.followup.prepare import MATRIX
from experiments.gemma.validate import read_json
from reelgpt.run import digest, write_json

ACTIONS = Path(__file__).with_name("resolution-actions.json")
OUTPUT = Path("results/gemma/e02/permission-resolution.json")
ORIGINS = Path("results/gemma/e02/permission-resolution-origins.json")


def resolve():
    audit, actions, matrix, origins = map(read_json, (PRIOR, ACTIONS, MATRIX, ORIGINS))
    ids = [r["experience_id"] for r in audit["records"]]
    if (len(ids) != 63 or len(set(ids)) != 63 or ids != [r["id"] for r in matrix["ordered_experiences"]]
            or audit["matrix_sha256"] != digest(MATRIX) or {key[3:6] for key in ids} != set(actions)
            or ids != [r["id"] for r in origins["records"]] or origins["source_sha256"] != matrix["corpus_sha256"]):
        raise ValueError("Resolution actions must cover the exact archived matrix")
    rows = []
    for row, origin in zip(audit["records"], origins["records"], strict=True):
        short = row["experience_id"][3:6]
        route, action = actions[short]
        scoped = row["prior_private_selected_text_training_clearance"]
        if scoped != (route == "scoped_review"):
            raise ValueError("Existing scoped permissions changed")
        evidence = row["permission_evidence"]
        rows.append({
            "experience_id": row["experience_id"], "source_url": row["original_source"],
            "classification_preserved": row["classification"],
            "source_licence_evidence": {**evidence, "resolution_origin_lookup": origin},
            "effective_scope": (
                "The earlier review ties the versioned licence and rights-holder evidence to these attributed selected observations. Preserve only the prior private scope."
                if scoped else
                "The recorded source claim identifies a potential basis. The unresolved authority, licence scope or contribution prevents relying on it for the exact selected text."
            ),
            "documented_private_content_scope": row["permitted_content_processing_in_existing_project_clearance"],
            "separate_diagnostic_authority": (
                "Stage 1 documented limited private clip diagnostics for this exact ZDF item. That scope alone does not cover training."
                if short == "027" else "No separate item-specific private diagnostic authority established in this review."
            ),
            "explicit_training_authority": "No training-specific grant documented.",
            "uncertainty": row["outstanding_uncertainty"], "exclusion_reason": row["exclusion_reason_for_original_review"],
            "resolution_route": route, "evidence_needed": action,
        })
    return {
        "matrix_sha256": digest(MATRIX), "prior_classification_sha256": digest(PRIOR),
        "resolution_origin_sha256": digest(ORIGINS), "resolution_origin_counts": origins["counts"],
        "review_actions_sha256": digest(ACTIONS), "classifications_preserved": audit["counts"],
        "route_counts": dict(Counter(r["resolution_route"] for r in rows)), "explicit_training_grants_found": 0,
        "data_ready": False, "records": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    write_json(parser.parse_args().output, resolve())
