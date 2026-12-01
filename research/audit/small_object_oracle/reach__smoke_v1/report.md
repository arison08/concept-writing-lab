# Can inputs 72 and 53 produce the required box and score corrections?

**Ground-truth-guided diagnostics on the 500 already-used tuning images: the dose grid's smallest recovering box-and-score correction versus what budget-matched edits of inputs 72 and 53 produce. Held-out scoring is pending.**

**Smoke run** on the first two subset images; it verifies the pipeline.

6 dose-recovered missed small objects with interior level-0 anchors, in 2 images. Each target's required correction is its smallest recovering dose setting (by α + δ/1.5): the encoded box change α(o_gt − o₀) plus a target-class logit change δ. Setting counts: {'a0_d0.5': 1, 'a0_d1.5': 1, 'a0.25_d0': 1, 'a0.5_d1.5': 1, 'a0.75_d0.25': 2}. Each arm's edit is the budget-limited least-squares solution toward that 5-component correction from the exact local Jacobian. The common L2 budget is 1.224, the full-strength natural input-72 change over the 3×3 window. [Protocol](../../../small_object_reach_protocol.md) · [Frozen subset](../reach_frozen__smoke_v1.json)

Verification: engine_vs_detector_max_abs 2.0e-06, zero_edit_identical True, patched_vs_engine_max_abs 6.3e-06, preservation_outside_max_abs 0.0e+00, jacobian_fd_max_abs 1.0e-08, jacobian_fd_max_rel 5.0e-06, layout_matches_freeze True, required_box_and_logit_exact True, dose_flag_agreement {'required_recovered_at_0_5': 6, 'of': 6}.

## Correction achieved by each arm (exact local responses)

| Arm | Fraction of required correction achieved | ≥ 0.5 | ≥ 0.9 | No progress | Linear edit needed / budget | Full correction within budget | IoU gain | Target-class probability gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| input72 | 0.264 [0.136, 0.346] | 0.0% | 0.0% | 0.0% | 17.82 [11.81, 32.42] | 0.0% | -0.004 [-0.010, 0.036] | -0.0007 [-0.0010, -0.0005] |
| input53 | 0.133 [0.062, 0.173] | 0.0% | 0.0% | 0.0% | 32.42 [14.87, 34.15] | 0.0% | 0.016 [0.003, 0.033] | 0.0007 [0.0002, 0.0012] |
| both | 0.323 [0.236, 0.411] | 0.0% | 0.0% | 0.0% | 8.39 [4.09, 13.37] | 0.0% | 0.001 [-0.014, 0.044] | -0.0003 [-0.0010, 0.0000] |
| required (dose setting) | 1 | — | — | — | — | — | 0.151 [0.021, 0.338] | 0.0182 [0.0082, 0.0276] |

Median [quartiles]. Fraction achieved is 1 − ‖exact − required‖/‖required‖ over the four encoded offsets and the logit. Linear edit needed / budget is ‖J⁺t‖/B.

| Arm | dx achieved/required | dy | dw | dh | logit | Median ‖linear − exact‖ |
|---|---:|---:|---:|---:|---:|---:|
| input72 | -0.11 (n=4) | -0.21 (n=4) | 0.57 (n=4) | -0.17 (n=4) | 0.15 (n=5) | 8.35e-02 |
| input53 | 0.06 (n=4) | 0.04 (n=4) | 0.12 (n=4) | 0.34 (n=4) | 0.02 (n=5) | 4.79e-02 |
| both | -0.15 (n=4) | -0.10 (n=4) | 0.57 (n=4) | -0.05 (n=4) | 0.30 (n=5) | 7.84e-02 |

## Normal postprocessing for the promising arm (both)

The arm was chosen by the prespecified rule (highest median fraction achieved: input72 0.264, input53 0.133, both 0.323). Its edits are added jointly per image to the projection input, and every box and class score comes from that patched forward. The required run writes each target's required box and logit change directly.

| IoU | Run | Subset targets recovered | Gross gains / losses (all objects) | Net small-object matches [95% CI] |
|---|---|---:|---:|---:|
| 0.50 | required correction | 6 of 6 | +6 / −0 | +6 |
| 0.50 | both edit (real) | 0 of 6 | +0 / −0 | +0 |
| 0.75 | required correction | 0 of 6 | +0 / −0 | +0 |
| 0.75 | both edit (real) | 0 of 6 | +2 / −0 | +0 |

| Run | AP small | AP50 small | AP75 small | AP all |
|---|---:|---:|---:|---:|
| baseline | 8.33 | 16.67 | 0.00 | 28.34 |
| required | 8.71 | 19.30 | 0.00 | 28.51 |
| arm | 8.33 | 16.67 | 0.00 | 27.97 |
