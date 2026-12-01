# Box edits designed from local sensitivity

Ground-truth-guided, post hoc diagnostic on 516 previously scored targets across 180 tuning images. A central-difference decoder Jacobian converts local encoded-offset sensitivity into relative center and dimension changes. The smallest-residual correction is constrained to the frozen bank’s input-72 RMS budget. Each designed edit is evaluated through the exact local head and clipped decoder. The average-sensitivity design leaves the target image out of the average. The bank oracle chooses using exact IoU and can abstain. The designed methods each propose one edit. No images were opened.

Candidate RMS cap 0.1020. Original bank changes reproduced within 1.5e-15.

| Method | Mean IoU gain [95% interval] | Fraction worsened |
|---|---:|---:|
| Frozen bank oracle | +0.0190 [+0.0172, +0.0210] | 0.0% |
| Design from average sensitivity | +0.0126 [+0.0097, +0.0155] | 26.5% |
| Design from recipient sensitivity | +0.0203 [+0.0175, +0.0230] | 11.9% |

Local design minus bank oracle +0.0012 [-0.0007, +0.0029].

Local design minus average design +0.0076 [+0.0059, +0.0098].

The constrained local design reduced the predicted norm of the normalized coordinate error by 6.9% on average. The norm and IoU are different objectives. This measures one input and one edit budget at a fixed anchor.
