# Recipient state and input 72 width sensitivity

Exploratory analysis on 333 saved cells from 46 boundary images. Each fold fixes the input-72 change at the training-image-weighted median per position and arm, or fixes the full recipient window at the training-image-weighted mean. Each direction is scored separately before averaging errors by image. The local head reconstructed measured real swaps with a maximum error of 2.08e−6. No images were opened and no full detector forwards were run.

| Condition | Width MAE [95% interval] |
|---|---:|
| Constant width | 0.2528 [0.2081, 0.3029] |
| Measured recipient, fixed input-72 change | 0.2309 [0.1822, 0.2869] |
| Fixed recipient, measured input-72 change | 0.2780 [0.2364, 0.3260] |
| Fixed recipient and change | 0.2576 [0.2143, 0.3061] |
| Measured recipient, fixed change, frozen ReLU6 regimes | 0.2325 [0.1838, 0.2891] |
| Measured recipient, fixed change, linearized Hardswish | 0.2310 [0.1823, 0.2871] |
| Measured recipient, fixed change, both local approximations | 0.2326 [0.1839, 0.2891] |

The measured recipient with a fixed change improved on the width constant by 0.0219 MAE [0.0030, 0.0391]. Local approximations based on the recipient’s starting activation regimes gave nearly the same errors. This supports a role for local sensitivity under the fixed-change intervention. It leaves open which subset of the recipient state is sufficient and whether pixels can predict it.
