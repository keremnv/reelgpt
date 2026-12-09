"""Classify training, private processing and open issues for all frozen E02 rows."""

import argparse
from collections import Counter
from pathlib import Path

from experiments.gemma.e02.build_permissions import OUTPUT as PRIOR_REVIEW
from experiments.gemma.followup.prepare import MATRIX
from experiments.gemma.validate import read_json
from reelgpt.run import digest, write_json

ORIGIN = Path("results/gemma/e02/completion-origin-claims.json")
OUTPUT = Path("results/gemma/e02/permission-classification.json")
MISSING_GRANTS = frozenset({"002", "013", "019", "025", "036", "037", "039", "042", "065"})
CORROBORATION = {
    "005": {
        "url": "https://tchap.numerique.gouv.fr/cgu/",
        "finding": "DINUM identifies the publisher and expressly allows links. These terms for the messaging application and website leave the exact presentation's reuse grant unresolved.",
    },
    "007": {
        "url": "https://blog.documentfoundation.org/blog/2025/08/22/video-new-features-in-libreoffice-25-8/",
        "finding": "The publisher identifies the exact feature video and links a PeerTube edition. This post does not resolve the retained observations or separately credited soundtrack.",
    },
    "011": {
        "url": "https://www.youtube.com/watch?v=uKw5kZzx_oU",
        "finding": "The title and project description match the DigiKnow video. An applicable licence for the retained observations remains unresolved.",
    },
    "018": {
        "url": "https://durian.blender.org/about/",
        "finding": "The project documents a CC BY 3.0 reuse grant. The trailer-specific recording and matching archived observations were reviewed in the earlier scoped determination. Neither source expressly addresses AI training.",
    },
    "047": {
        "url": "https://www.youtube.com/watch?v=HptECoMY8ow",
        "finding": "The matching tutorial is published by Mergin Maps. This corroborates original source identity. The mirror's licence version, underlying map text and exact sidecar scope remain unresolved.",
    },
    "051": {
        "url": "https://t.me/s/lainvisible/3147",
        "finding": "La Invisible's own feed forwards the matching wording from Sindicato de Inquilinas de Málaga and links the exact PeerTube post. Obtain the upstream campaign's grant or evidence the reposting account can license the words.",
    },
}


def classify():
    earlier, refresh, matrix = map(read_json, (PRIOR_REVIEW, ORIGIN, MATRIX))
    if (earlier["archived_matrix_sha256"] != digest(MATRIX)
            or earlier["corpus_sha256"] != matrix["corpus_sha256"]
            or refresh["source_sha256"] != matrix["corpus_sha256"]):
        raise ValueError("Unexpected frozen evidence inputs")
    ids = [row["id"] for row in matrix["ordered_experiences"]]
    if not (len(ids) == len(set(ids)) == 63 and ids == [row["experience_id"] for row in earlier["records"]]
            and ids == [row["id"] for row in refresh["records"]]):
        raise ValueError("Permission classification must cover all 63 observations in order")
    rows = []
    for historic, current in zip(earlier["records"], refresh["records"], strict=True):
        ident = historic["experience_id"]
        short = ident[3:6]
        scoped = historic["training_eligible"]
        if scoped:
            status = "limited_private_scope"
            activities = ["format selected archived text", "private research training on selected text",
                          "retain attributed selected text and necessary checkpoints privately"]
            outstanding = "A training-specific grant was not located. Media and public release of text, outputs or checkpoints were outside the scoped project clearance."
            exclusion = None
        else:
            status = "missing_permission_evidence" if short in MISSING_GRANTS else "ambiguous_permission"
            activities = []
            outstanding = historic["exclusion_reason"]
            exclusion = outstanding
        rows.append({
            "experience_id": ident, "frozen_exposure": historic["frozen_exposure"],
            "original_source": historic["source_url"], "source_uuid": historic["source_uuid"],
            "publisher_account": historic["publisher_account"], "publisher_channel": historic["publisher_channel"],
            "permission_evidence": {
                "origin_metadata": historic["source_metadata_url"], "archive_claim": historic["archive_licence_claim"],
                "latest_origin_lookup": current,
                "matched_grant_in_prior_review": historic["applicable_permission_evidence"],
                "additional_public_evidence": CORROBORATION.get(short),
            },
            "classification": status,
            "permitted_content_processing_in_existing_project_clearance": activities,
            "prior_private_selected_text_training_clearance": scoped,
            "explicit_model_training_permission_documented": False,
            "explicit_training_prohibition_documented": False,
            "outstanding_uncertainty": outstanding,
            "exclusion_reason_for_original_review": exclusion,
        })
    return {
        "checked_utc": refresh["checked_utc"],
        "authority": "Project evidence review of exact selected observations, including prior scoped determinations. Public metadata access and internal evidence review do not authorise content reuse.",
        "permission_gate": "blocked",
        "corpus_sha256": matrix["corpus_sha256"],
        "matrix_sha256": digest(MATRIX),
        "prior_review_sha256": digest(PRIOR_REVIEW),
        "live_metadata_sha256": digest(ORIGIN),
        "counts": {k: sum(row["classification"] == k for row in rows) for k in (
            "limited_private_scope", "missing_permission_evidence", "ambiguous_permission", "explicitly_prohibited",
        )},
        "explicit_model_training_grants_documented": 0,
        "latest_origin_status_counts": dict(Counter(r["status"] for r in refresh["records"])),
        "records": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    write_json(parser.parse_args().output, classify())
