# Shared edit directions for small-object box correction

On 516 fixed anchors across 180 already-used tuning images, five image-disjoint folds learn a shared basis from the mean squared normalized box sensitivity (the image-weighted average of JᵀJ). The basis is learned without ground-truth correction vectors. At evaluation, the target box specifies the desired correction, and each recipient uses its measured local sensitivity to choose coefficients. All conditions share the original input-72 total L2 cap. Exact local-head and clipped-decoder results score each proposed edit. Random controls average eight independent orthonormal bases per fold and rank. No images were opened.

| Edit space | Decoded IoU gain [95% image interval] |
|---|---:|
| Input 53 alone | +0.0163 [+0.0141, +0.0184] |
| Input 72 alone | +0.0203 [+0.0175, +0.0230] |
| Unrestricted 53 and 72 | +0.0256 [+0.0223, +0.0289] |
| Two shared directions | +0.0189 [+0.0154, +0.0223] |
| Two random directions | +0.0086 [+0.0074, +0.0098] |
| Four shared directions | +0.0229 [+0.0195, +0.0261] |
| Four random directions | +0.0122 [+0.0106, +0.0137] |

Unrestricted both minus input 72 +0.0054 [+0.0044, +0.0063].
Four shared minus four random +0.0107 [+0.0087, +0.0126].
Four shared minus unrestricted -0.0028 [-0.0033, -0.0023].

The two and four shared directions retain about 74% and 89% of squared normalized box sensitivity, respectively, on held-out recipients. The single-input-72 condition reproduced the previous design. This experiment measures fixed-anchor geometric control using ground truth. Class scores and final postprocessing remain outside its scope.
