# Vertical phase classification trace (v1)

Previously evaluated patches from 38 images. Type-5 person-minus-background logit at the fixed cell.
Contrast is the average response across both signs of aligned vertical edits minus the same shuffled average.
Post-depthwise activations times the person-minus-background readout weights sum to the measured contrast.
An upstream input-53 patch is measured separately from classification-head readout channels.
Replay checks {'saved_direct': 0.0, 'saved_isolated': 0.0, 'channel_sum': 3.566214109809729e-06, 'rms': 0.0}. [4000:5000] stayed sealed.

The original effect was selected from the phase study. The 19/19 split tests shortlist transfer within these previously exposed images. It does not independently confirm the original signal.

Eight channels chosen on discovery by mean absolute contribution: [508, 628, 597, 427, 176, 390, 22, 411].
Weight-only control: [193, 446, 427, 390, 70, 628, 597, 508]. Discovery median constant: -0.05349.

| Evaluation margin change | Image-weighted mean [95% interval] |
|---|---:|
| measured | +0.0137 [-0.0211, +0.0488] |
| via53 | +0.0022 [-0.0030, +0.0075] |

| Prediction | MAE | Eight minus this MAE |
|---|---:|---:|
| eight | +0.0577 [+0.0454, +0.0701] | n/a |
| weight_control | +0.0712 [+0.0564, +0.0868] | -0.0135 [-0.0245, -0.0039] |
| zero | +0.1124 [+0.0843, +0.1414] | -0.0547 [-0.0791, -0.0301] |
| constant | +0.1245 [+0.0944, +0.1571] | -0.0668 [-0.0953, -0.0394] |
| via53 | +0.1135 [+0.0861, +0.1418] | -0.0558 [-0.0809, -0.0307] |

| Selected channel | Evaluation signed contribution |
|---|---:|
| 508 | +0.0012 [-0.0026, +0.0053] |
| 628 | +0.0099 [-0.0018, +0.0282] |
| 597 | -0.0027 [-0.0059, +0.0002] |
| 427 | +0.0002 [-0.0071, +0.0075] |
| 176 | -0.0003 [-0.0048, +0.0040] |
| 390 | +0.0002 [-0.0049, +0.0044] |
| 22 | -0.0038 [-0.0074, -0.0009] |
| 411 | -0.0016 [-0.0039, +0.0008] |
