# E02 · Permission resolution routes

10 December 2026 · [Frozen protocol](e02-representations.md) · [Previous item audit](e01-e02-completion.md#e02-permissions) · [Memory investigation](e02-memory-results.md)

**The original 63-item corpus is still blocked.** The new register joins the previous item-level classification, exact origin, licence and permission evidence, scope, outstanding uncertainty and exclusion to a distinct action for each row. All 63 IDs and the original order match the immutable matrix. No new access or permission was assumed, and no contributor was contacted. [Per-item resolution register](../../results/gemma/e02/permission-resolution.json) · [Original classification](../../results/gemma/e02/permission-classification.json)

| Resolution route | Items | Evidence to obtain |
| --- | ---: | --- |
| Identified source, scope missing | 12 held | Start with the named original publisher or creator. Match the exact selected text and obtain an explicit scope for private training and retention. |
| Publisher and contributing rights | 22 held | Resolve each applicable credited or separately supplied contribution, including subtitle tracks, software or map text, lyrics, and collective copy. Verify what reaches the learner and who can grant it. |
| Acquisition risk | 21 held | Reposts with an uncertain original, multi-participant speech, student or school material, game footage or identifiable third-party contributions have multiple unresolved dependencies. Some may prove impractical to clear as exact records. |
| Existing private selected-text scope | 8 | Recheck each applicable versioned grant and its scope. Preserve attribution and ask for explicit coverage for model training and necessary retained artefacts before using the frozen corpus. |

The route counts preserve the prior classifications of 46 ambiguous, nine missing sufficient evidence and eight with earlier scoped evidence. No reviewed grant expressly names model training. The route column records who or what evidence would resolve the case. It does not add licence permissions.

The new public metadata check matched the archived UUID and licence claims on 59 origins. The origin lookups for `pt-030`, `pt-035`, `pt-037` and `pt-038` remain unavailable. The refreshed responses add traceability and leave the prior classifications intact. [New origin checks](../../results/gemma/e02/permission-resolution-origins.json)

## Scope checks

- **Private diagnostic processing, training and release differ.** An attributable Creative Commons grant can cover copying or adaptation within its terms when the licensor controls the selected work. That does not establish authorization over additional contributors, nor does the label itself expressly approve model training. Preserve the eight existing scoped assessments as recorded. Seek unambiguous terms on handling the exact text, private fine-tuning, access to checkable intermediate copies and retention of adapters and optimiser state. Public redistribution and ShareAlike obligations need review as applicable. [Creative Commons guidance](https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/)
- **Eight prior clearances.** Fairkom's two tutorials, the three ZDF/3sat explainers, the Sintel trailer, the Gina Wittemann exercise and Doctor Popular's video have item-linked evidence in the register. The ZDF clinical-death clip also has a separately documented Stage 1 diagnostic scope. That evidence establishes the earlier permitted processing, and the later scoped selected-text assessment relies on the exact ZDF reuse grant. Keep the two decisions distinct. [Stage 1 exact-scope review](../stage1-execution-gate.md#window-a--exact-retained-pilot)
- **Software and content rights.** The Mergin Maps publisher's licensing page distinguishes its proprietary and open-source products, with GPL coverage for the mobile app and QGIS plugin. This corroborates the project but leaves its specific QR tutorial, recorded map data, words in the captured interface and archived sidecar unresolved. Clearance requires the exact contribution chain. [Mergin Maps licensing](https://merginmaps.com/docs/misc/licensing/) · [Exact original tutorial](https://www.youtube.com/watch?v=HptECoMY8ow)

Resolve the straightforward publisher cases first if outreach is later authorised. Use the exact ID, selected-channel fingerprint, creator/source, purpose, copying and retention periods, access and release restrictions, and proof of authority for any separate contributors in every request. Confirm the permission scope without reprocessing held content. If an irreducible case cannot be cleared, treat that as an acquisition decision. Keep the original snapshot and seek approval before freezing a replacement common corpus. Running only the eight previously scoped items would change the agreed study.

Build the register from the preserved audit and the checked-in action list with `python -m experiments.gemma.e02.resolve_permissions`. The register retains the exact references and earlier classification hash.
