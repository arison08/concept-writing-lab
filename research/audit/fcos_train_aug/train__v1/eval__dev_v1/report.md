# FCOS training-augmentation development evaluation (research/audit/fcos_train_aug/train__v1/eval__dev_v1)

277 tuning images, original images at the default resize. Rows compare the arm against the reference named in the arm column; the cohort is the reference model's [0.30, 0.50) matches.

| Arm | Cohort | Recovered ≥ threshold | Lost match | Δ score (retained) | Δ FP / image | Lost ≥ threshold / image | Net TP ≥ threshold / image | Clip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `scale_aug vs default` | 165 | 10.9% [6.5, 15.6] | 1.2% [0.0, 3.1] | +0.008 [+0.001, +0.014] | -0.108 [-0.173, -0.032] | +0.040 [+0.018, +0.065] | +0.029 [-0.011, +0.069] | 0.00% |
| `default vs pretrained` | 150 | 2.7% [0.0, 6.4] | 2.7% [0.6, 5.5] | -0.005 [-0.010, +0.001] | +0.069 [+0.004, +0.126] | +0.105 [+0.069, +0.144] | -0.090 [-0.134, -0.047] | 0.00% |
| `scale_aug vs pretrained` | 150 | 6.0% [2.7, 9.6] | 2.0% [0.0, 4.5] | +0.001 [-0.006, +0.008] | -0.040 [-0.094, +0.014] | +0.094 [+0.061, +0.130] | -0.061 [-0.105, -0.022] | 0.00% |

Miss census by model: {'pretrained': {'no_localized_candidate': 39, 'candidate_removed_in_postprocess': 63, 'claimed_by_other_annotation': 1}, 'default': {'no_localized_candidate': 35, 'candidate_removed_in_postprocess': 71, 'claimed_by_other_annotation': 0}, 'scale_aug': {'no_localized_candidate': 37, 'candidate_removed_in_postprocess': 65, 'claimed_by_other_annotation': 0}}
