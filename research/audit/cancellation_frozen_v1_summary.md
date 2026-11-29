# Frozen test: cancellation vs magnitude for reversals, into_active:dw (v1)

Manifest `research/audit/cancellation_frozen_manifest_v1.json` (written before scoring). Rows `research/audit/shortlist_fresh_v1.json`, val2017 [3000:3200], records only. Prior exposure: shortlist_fresh_v1 (registered by research/audit/shortlist_fresh_manifest_v1.json) scored image-weighted MAE for raw, corrected and direction-only predictions and image-weighted sign agreement under the 0.05 rule (into_active:dw raw 0.80). No sign-error type breakdown, reversal count, contribution ratio or per-pair flag has been computed on these rows. The cancellation endpoint was chosen on discovery only.

Gate: {'sum_identity_max_abs': 0.0, 'population_min_abs_contribution_sum': 0.05164329707622528, 'passed': True}. Slice: {'inside_eval_slice': True, 'disjoint_from_rome_edit_evaluation_4000_5000': True}.

## Verdict: cancellation better

Population (|S| ≥ 0.05): 6153 of 7669 pairs, 193 images. Reversals: 302 in 99 images.

| flag | reversals caught | fraction [95% image CI] |
|---|---:|---|
| abs | 133.00 / 302 | 0.440 [0.385, 0.505] |
| cancellation | 165.00 / 302 | 0.546 [0.493, 0.612] |

**Endpoint D = +0.106 [+0.042, +0.171]** (5000 bootstrap replicates). Discovery: +0.164 (43 vs 32 of 67).

## Secondary (descriptive)

| readout | abs | cancellation | 2-group |
|---|---:|---:|---:|
| all population sign errors, q 0.20 | 0.462 | 0.501 | 0.496 |
| moved_pred_zero, q 0.20 | 0.592 | 0.224 | 0.204 |
| reversals, q 0.10 | 0.242 | 0.381 | 0.378 |
| reversals, q 0.30 | 0.573 | 0.649 | 0.642 |
| error rate among flagged, q 0.20 | 0.132 | 0.143 | 0.141 |

All-pairs readout (all sign errors caught at 20%): abs_sum 0.800, cancellation 0.568
Reversal concentration: {'images_with_reversals': 99, 'max_reversals_one_image': 13, 'top5_image_share': 0.17218543046357615}
