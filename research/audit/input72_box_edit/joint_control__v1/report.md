# Joint control of box geometry and class score

Ground-truth-guided diagnostic on 516 already-scored local windows across 180 tuning images. Shared directions were learned on other images in each fold. Every method used the same total L2 budget as the earlier input-72 edit. We scale relative box-coordinate changes by 0.2 and logit changes by 0.5 in the constrained design objective. This experiment uses the earlier width-error cohort, with +0.5 as a reference score target from the dose grid. It measures a fixed anchor and does not rerun postprocessing.

| Edit space | IoU change | Target logit change | Target probability change |
|---|---:|---:|---:|
| Four box-trained directions | +0.02148 [+0.01792, +0.02482] | +0.02101 [+0.01726, +0.02513] | -0.00002 [-0.00010, +0.00006] |
| Four joint-trained directions | +0.02136 [+0.01780, +0.02469] | +0.02296 [+0.01906, +0.02725] | -0.00001 [-0.00008, +0.00007] |
| Unrestricted 53 and 72 | +0.02389 [+0.02044, +0.02718] | +0.02558 [+0.02172, +0.02982] | -0.00000 [-0.00007, +0.00007] |
| Four random directions | +0.01136 [+0.00972, +0.01292] | +0.01099 [+0.00919, +0.01293] | +0.00000 [-0.00003, +0.00004] |

Joint minus box-trained IoU -0.00012 [-0.00025, +0.00000]. Joint minus box-trained logit +0.00195 [+0.00156, +0.00236].

No selected edit reached the +0.5 logit reference. The probabilities are computed from all class logits, including background. The predicted full nonlinear target-logit change agreed with the actual local classification modules within 4.02e-06. No images were opened.
