# Can inputs 72 and 53 produce the required box and score corrections?

**Ground-truth-guided diagnostics on the 500 already-used tuning images: the dose grid's smallest recovering box-and-score correction versus what budget-matched edits of inputs 72 and 53 produce. Held-out scoring is pending.**

689 dose-recovered missed small objects with interior level-0 anchors, in 186 images. Each target's required correction is its smallest recovering dose setting (by α + δ/1.5): the encoded box change α(o_gt − o₀) plus a target-class logit change δ. Setting counts: {'a0_d0.25': 53, 'a0_d0.5': 37, 'a0_d1': 46, 'a0_d1.5': 26, 'a0.25_d0': 76, 'a0.25_d0.25': 39, 'a0.25_d0.5': 12, 'a0.25_d1': 26, 'a0.25_d1.5': 18, 'a0.5_d0': 70, 'a0.5_d0.25': 18, 'a0.5_d0.5': 15, 'a0.5_d1': 27, 'a0.5_d1.5': 29, 'a0.75_d0': 65, 'a0.75_d0.25': 36, 'a0.75_d0.5': 15, 'a0.75_d1': 14, 'a0.75_d1.5': 24, 'a1_d0': 15, 'a1_d0.25': 6, 'a1_d0.5': 4, 'a1_d1': 14, 'a1_d1.5': 4}. Each arm's edit is the budget-limited least-squares solution toward that 5-component correction from the exact local Jacobian. The common L2 budget is 1.224, the full-strength natural input-72 change over the 3×3 window. [Protocol](../../../small_object_reach_protocol.md) · [Frozen subset](../reach_frozen__tune_v1.json)

Verification: engine_vs_detector_max_abs 4.4e-06, zero_edit_identical True, patched_vs_engine_max_abs 2.2e-05, preservation_outside_max_abs 0.0e+00, jacobian_fd_max_abs 1.8e-08, jacobian_fd_max_rel 4.0e-06, layout_matches_freeze True, required_box_and_logit_exact True, dose_flag_agreement {'required_recovered_at_0_5': 683, 'of': 689}.

## Correction achieved by each arm (exact local responses)

| Arm | Fraction of required correction achieved | ≥ 0.5 | ≥ 0.9 | No progress | Linear edit needed / budget | Full correction within budget | IoU gain | Target-class probability gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| input72 | 0.209 [0.109, 0.370] | 11.9% | 0.3% | 0.4% | 14.14 [7.08, 28.73] | 0.1% | 0.017 [-0.008, 0.049] | -0.0010 [-0.0026, 0.0001] |
| input53 | 0.151 [0.078, 0.282] | 8.4% | 0.1% | 0.3% | 17.84 [8.13, 34.81] | 0.1% | 0.011 [-0.005, 0.032] | 0.0003 [-0.0010, 0.0013] |
| both | 0.274 [0.158, 0.460] | 22.1% | 0.9% | 0.3% | 6.75 [3.52, 12.98] | 1.3% | 0.021 [-0.008, 0.056] | -0.0004 [-0.0020, 0.0009] |
| required (dose setting) | 1 | — | — | — | — | — | 0.197 [0.080, 0.389] | 0.0195 [0.0000, 0.0371] |

Median [quartiles]. Fraction achieved is 1 − ‖exact − required‖/‖required‖ over the four encoded offsets and the logit. Linear edit needed / budget is ‖J⁺t‖/B.

| Arm | dx achieved/required | dy | dw | dh | logit | Median ‖linear − exact‖ |
|---|---:|---:|---:|---:|---:|---:|
| input72 | 0.16 (n=527) | 0.16 (n=527) | 0.38 (n=527) | 0.33 (n=527) | 0.11 (n=463) | 7.77e-02 |
| input53 | 0.10 (n=527) | 0.05 (n=527) | 0.18 (n=527) | 0.30 (n=527) | 0.10 (n=463) | 5.06e-02 |
| both | 0.19 (n=527) | 0.21 (n=527) | 0.40 (n=527) | 0.43 (n=527) | 0.18 (n=463) | 8.83e-02 |

## Normal postprocessing for the promising arm (both)

The arm was chosen by the prespecified rule (highest median fraction achieved: input72 0.209, input53 0.151, both 0.274). Its edits are added jointly per image to the projection input, and every box and class score comes from that patched forward. The required run writes each target's required box and logit change directly.

| IoU | Run | Subset targets recovered | Gross gains / losses (all objects) | Net small-object matches [95% CI] |
|---|---|---:|---:|---:|
| 0.50 | required correction | 683 of 689 | +683 / −7 | +677 [+566, +794] |
| 0.50 | both edit (real) | 69 of 689 | +76 / −18 | +57 [+37, +79] |
| 0.75 | required correction | 60 of 689 | +61 / −0 | +61 [+41, +83] |
| 0.75 | both edit (real) | 1 of 689 | +11 / −11 | +1 [-6, +7] |

| Run | AP small | AP50 small | AP75 small | AP all |
|---|---:|---:|---:|---:|
| baseline | 1.85 | 5.82 | 0.91 | 24.58 |
| required | 4.87 | 18.15 | 1.31 | 24.97 |
| arm | 1.85 | 6.03 | 0.91 | 24.59 |
