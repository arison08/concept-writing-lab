# Matched-anchor repairability test

Exploratory replay on saved tuning windows. All targets use the same level-0 type-5 anchor family. Pairs match category and width-correction direction and pass calipers on baseline IoU, log box dimensions and normalized four-coordinate correction. The score-matched subset also passes a target-class log-odds caliper using exact anchor joins to the census. Each image enters at most one pair per comparison. The 92 frozen patterns were offered with both signs, at the same RMS, alongside no edit. All exact responses and estimates used the local head. No images were opened.

| Pairing | Pairs | Local / average rank agreement | Local / average MAE for identical edits | Local minus average MAE [95% interval] | Median absolute best-gain gap |
|---|---:|---:|---:|---:|---:|
| geometry | 45 | 93.3% / 62.2% | 0.0015 / 0.0115 | -0.0100 [-0.0115, -0.0085] | 0.0085 |
| geometry and score | 25 | 100.0% / 56.0% | 0.0017 / 0.0143 | -0.0126 [-0.0152, -0.0101] | 0.0082 |

Rank agreement asks which of the two recipients has the greater best-candidate IoU gain. Identical-edit error is the error in predicting the difference between the two recipients for the same perturbation. The average-sensitivity estimate uses the real baseline geometries and a shared sensitivity estimated outside both images in each pair. Ground truth supplies the correction geometry and scores IoU. Pair bootstrap intervals are conditional on the fixed bank. The observed separation does not establish an inference-time quality signal or a detection gain.
