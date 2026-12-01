# Eight-channel recipient sensitivity on development images

Exploratory replay on 333 cells across 46 images. All conditions use the same input-72 change, estimated as the image-weighted median on other folds. Only measured recipient windows vary by cell. Width MAE scores both directions separately.

| Channel set or baseline | Width MAE |
|---|---:|
| full | 0.2309 |
| shortlist | 0.2324 |
| control | 0.2348 |
| three | 0.2376 |
| 229 | 0.2627 |
| constant | 0.2528 |
| zero | 0.2551 |

Shortlist minus full +0.0015 [-0.0025, +0.0052]. The upper bound falls below the 0.01 MAE margin chosen for this development test.
Shortlist minus magnitude control -0.0025 [-0.0096, +0.0057].
Shortlist minus constant -0.0204 [-0.0350, -0.0044].

The eight-channel readout retains the recipient-conditioned advantage under this fixed change. It still uses measured upstream recipient activations. Reducing the width readout to eight channels leaves open how to estimate their starting sensitivities from pixels.
