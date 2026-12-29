# M4 P5 prototype scope amendment v1 — DEVELOPMENT AUTHORIZED, FINAL APPROVAL PENDING

Date prepared: 2026-11-26 (Asia/Calcutta). The owner authorized development in this **native Windows, single-user, non-production prototype** direction; final protocol approval and freeze remain pending. This document does not amend `docs/m4/M4_PLAN.md` or the authoritative `docs/m4/M4_THRESHOLDS.md`, authorize a held-out run, or close P5. P3 remains NO-GO. The frozen P5 V1/V2 failures and unscored V3 inputs remain preserved.

## Evidence and reason for the proposed scope

The preserved P5 V2 first attempt had confirmed-cut recall 0.50. Later V3 *synthetic development* results show conservative confirmed-cut precision 1.00 and recall 0.80 over 1,000 constructed positives and 1,000 negatives. An experimental aggressive rule reached recall 1.00 but precision 0.7143. The 200 subtle-cut cases remain uncertain. A 200-case observational-equivalence construction gives identical frames and PTS to a persistent foreground occlusion and a local scene change; frame pixels and PTS alone cannot distinguish their latent histories. See `reports/m4_standalone/M4_P5_V3_DEVELOPMENT_REPORT.md`. Neither development result is official acceptance or a real CCTV performance estimate.

## Proposed prototype behavior

| Output state | Meaning | Processing consequence | Scoring consequence |
|---|---|---|---|
| `scene_cut` | Available evidence supports a confirmed cut under the approved detector rule. | End the current stabilization segment. | May count as a confirmed positive only when independent truth supports it. |
| `scene_cut_candidate` | A change might be a cut, foreground occlusion, illumination change, or another ambiguous event. | Conservatively end the stabilization segment; retain the uncertain label and reason. | Never count as a confirmed-cut true positive. Count as a miss if the formal truth is a cut. |
| Continuous transition | No confirmed cut or candidate under the current rule. | Continue only if registration and reliability gates allow it. | Count under the applicable negative/false-negative definitions. |

The prototype may use uncertainty to prevent cross-boundary warps or plate fusion. It must not turn a candidate into a confirmed cut in reports, logs, API output, or acceptance counts. A split is a safety action, not evidence of a physical scene cut.

- A decoded frame may be labelled an **exact decoded-pixel duplicate** only when the actual decoded pixels match under the documented comparison. Re-encoded or visually similar frames remain `VISUALLY_SIMILAR_UNVERIFIED` candidates unless an independent capture-identity signal is available. No source-frame identity is inferred from visual similarity alone.
- A PTS event reports **observed timestamp spacing**. It does not prove that a source frame was omitted: VFR and omitted intermediate frames can have the same observed spacing. Missing or contradictory PTS must fail closed under the existing policy.
- A manually supplied OSD ROI may be used for this prototype if its coordinates, source, operator, and applicable frames are recorded. This is an operator-supplied exclusion, not inferred OSD detection. An ROI must not be silently promoted to an independently detected mask.
- Inferred foreground masks are experimental until tested against independent annotations, including their effect on background registration. Construction masks cannot be substituted for inferred masks in end-to-end scoring. If inference cannot establish usable background, decline masking or registration explicitly.
- The P4 reliability decision remains authoritative for whether a frame is warped. Rejected frames remain unwarped and excluded from fusion; no identity transform is silently substituted.

## Acceptance separation

The original formal P5 gate remains **precision and recall ≥0.98 for duplicate, gap, and scene-cut events**, with its original population and difficult cases. Formal P5 remains **NO-GO**. A future prototype verdict, if approved, will be reported as `PROTOTYPE_SCOPE_ACCEPTED` or `PROTOTYPE_SCOPE_NO_GO` alongside, never in place of, the formal verdict. The proposed narrower observable-event population and separate safety/utility gates are in `P5_PROTOTYPE_VALIDATION_PROTOCOL_v1_DRAFT.md`. Any narrowing of event meaning or population is a scope decision requiring explicit owner approval and rationale; it is not a retrospective reinterpretation of the original P5 result.

## Approval requested

Approve or amend: (1) this three-state safety behavior and separate prototype verdict; (2) exact duplicate and observed-PTS meanings; (3) the operator-supplied OSD ROI limitation; (4) independent inferred-mask validation requirement; (5) the separately proposed prototype metrics and population in the companion protocol. Approval does not authorize a held-out run by itself; the final dataset/configuration freeze and execution require a separate explicit authorization.
