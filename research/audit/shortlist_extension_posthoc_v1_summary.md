# Shortlist plus frozen channels on all into_active:dw pairs (v1)

**POST HOC analysis of previously used records** ([3000:3200], 7,669 pairs, 193 images). The five channels were nominated to explain reversal remainders, and this all-pairs endpoint was chosen after the reversal evaluation on the same pairs. No model or image was used; [4000:5000] is untouched.

Checks: replay vectors match the saved rows (S 0.0e+00, M 0.0e+00, 672-sum 6.0e-06). The saved fresh-test raw and corrected MAE and sign agreement are reproduced within 1e-9. Slice {'inside_eval_slice': True, 'disjoint_from_rome_edit_evaluation_4000_5000': True}.

| prediction | image-weighted MAE [95% CI] | image-weighted sign agreement [95% CI] | pooled MAE | pooled sign agreement |
|---|---|---|---:|---:|
| raw shortlist | 1.105 [1.060, 1.151] | 0.800 [0.786, 0.814] | 1.138 | 0.777 |
| shortlist + L [621, 255, 554, 596, 135] | 0.369 [0.356, 0.382] | 0.953 [0.946, 0.958] | 0.376 | 0.948 |
| shortlist + C [653, 484, 65, 331, 402] | 0.967 [0.923, 1.012] | 0.833 [0.819, 0.847] | 1.009 | 0.809 |
| corrected shortlist (S + 0.8632; reference) | 0.790 [0.751, 0.828] | 0.841 [0.826, 0.855] | 0.847 | 0.820 |

## Paired differences (image bootstrap)

| contrast | MAE difference | sign-agreement difference |
|---|---|---|
| plus_list − raw | -0.736 [-0.772, -0.702] | +0.153 [+0.139, +0.167] |
| plus_control − raw | -0.138 [-0.149, -0.128] | +0.033 [+0.021, +0.045] |
| plus_list − plus_control | -0.598 [-0.635, -0.563] | +0.120 [+0.106, +0.133] |
| plus_list − corrected | -0.421 [-0.454, -0.388] | +0.112 [+0.099, +0.125] |

## Transitions from raw to plus_list (pairs / images)

| transition | pairs | images |
|---|---:|---:|
| right_to_wrong:moved_pred_zero | 80 | 59 |
| right_to_wrong:opposite_sign | 31 | 26 |
| right_to_wrong:zero_pred_moved | 47 | 41 |
| unchanged_right | 5799 | 193 |
| unchanged_wrong | 165 | 92 |
| wrong_to_right:moved_pred_zero | 12 | 12 |
| wrong_to_right:opposite_sign | 273 | 88 |
| wrong_to_right:zero_pred_moved | 1183 | 175 |
| wrong_to_wrong:moved_pred_zero_sign_flipped | 21 | 19 |
| wrong_to_wrong:opposite_sign->zero_pred_moved | 20 | 18 |
| wrong_to_wrong:zero_pred_moved->opposite_sign | 38 | 34 |

Predicted-category changes involving zero: +0->+1 833 (165 images), +0->-1 468 (147 images), +1->+0 46 (41 images), -1->+0 33 (31 images).
Predicted category raw → plus_list: {'-1->-1': 583, '-1->+0': 33, '-1->+1': 219, '+0->-1': 468, '+0->+0': 215, '+0->+1': 833, '+1->-1': 106, '+1->+0': 46, '+1->+1': 5166}.

## Transitions from raw to plus_control (pairs / images)

| transition | pairs | images |
|---|---:|---:|
| right_to_wrong:moved_pred_zero | 45 | 40 |
| right_to_wrong:opposite_sign | 117 | 62 |
| right_to_wrong:zero_pred_moved | 223 | 104 |
| unchanged_right | 5572 | 193 |
| unchanged_wrong | 736 | 160 |
| wrong_to_right:moved_pred_zero | 10 | 9 |
| wrong_to_right:opposite_sign | 70 | 45 |
| wrong_to_right:zero_pred_moved | 554 | 156 |
| wrong_to_wrong:opposite_sign->zero_pred_moved | 41 | 30 |
| wrong_to_wrong:zero_pred_moved->opposite_sign | 301 | 111 |

Predicted-category changes involving zero: +0->+1 468 (152 images), +0->-1 432 (133 images), +1->+0 208 (103 images), -1->+0 66 (53 images).
Predicted category raw → plus_control: {'-1->-1': 729, '-1->+0': 66, '-1->+1': 40, '+0->-1': 432, '+0->+0': 616, '+0->+1': 468, '+1->-1': 147, '+1->+0': 208, '+1->+1': 4963}.
