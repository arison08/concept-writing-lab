# Reversal channels: frozen evaluation on [3000:3200] (v1)

Manifest `research/audit/reversal_channels_manifest_v1.json`. Prior exposure: [3000:3200] rows were used by shortlist_fresh_v1 (MAE and aggregate sign agreement) and by the frozen cancellation test (cancellation_frozen_v1: reversal counts, 302 in 99 images, and flag performance from the three shortlist contributions). No contribution of any channel outside {229, 173, 43} has been saved or analysed on this slice; the fresh test computed the 672-channel sum only as a reconstruction check.

Gate: replay vs saved rows {'sum_vs_measured_max_abs': 6.0041719434078544e-06, 'explicit_vs_real_max_abs': 7.62939453125e-06, 'S_vs_saved_max_abs': 0.0, 'shortlist_channels_vs_saved_max_abs': 0.0, 'M_vs_saved_max_abs': 0.0, 'unmatched_pairs': 0, 'pairs': 7669, 'saved_pairs': 7669, 'passed': True}.

Frozen list L [621, 255, 554, 596, 135]; control C [653, 484, 65, 331, 402]. 302 reversal pairs in 99 images.

## Recurrence: substantial. Specificity: reversal-specific.

- E_L (share of R explained by L) 0.799 [0.731, 0.867]
- E_C (magnitude control) -0.037 [-0.114, 0.039]
- E_L − E_C +0.836 [0.705, 0.969]
- oracle top-5 per pair 1.435 [1.343, 1.528]; E_L/O 0.557
- reversal images with positive list share 0.980
- by reversal type {'S-M+': {'pairs': 199, 'images': 77, 'E_L': 0.9089804099177228}, 'S+M-': {'pairs': 103, 'images': 61, 'E_L': 0.6582240759484153}}
- list contribution aligned to sign(R): {'reversal': 0.7349432256565299, 'non_reversal_nonzero_S': 0.8941951809159309}

## Sign recovery (descriptive): S + set contributions in M's 0.05-rule category, reversal pairs

| set | direction | evaluation recovered / pairs | images with a recovery / images | discovery (in-sample) |
|---|---|---:|---:|---:|
| list | all | 273 / 302 (0.904) | 88 / 99 | 61 / 67 (0.910) |
| list | S-M+ | 188 / 199 (0.945) | 70 / 77 | 44 / 46 (0.957) |
| list | S+M- | 85 / 103 (0.825) | 49 / 61 | 17 / 21 (0.810) |
| control | all | 70 / 302 (0.232) | 45 / 99 | 16 / 67 (0.239) |
| control | S-M+ | 35 / 199 (0.176) | 24 / 77 | 7 / 46 (0.152) |
| control | S+M- | 35 / 103 (0.340) | 26 / 61 | 9 / 21 (0.429) |
