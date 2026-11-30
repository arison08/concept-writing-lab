# Orientation transfer (v1)

Fixed pilot orientations, 32 px period, matched 0.24 RMS contrast before blending.
Four new interior cells, four matched phases, circular tapered aperture.
Natural backgrounds are reused discovery images. The gray-aperture recipient is the patch control.
All differences are preferred minus orthogonal, with paired image-bootstrap intervals for natural contexts.

| Context and input | Upstream activation | 229 gate | Width via 229 | Full width | Opening rate, preferred / orthogonal | Positive activation images |
|---|---:|---:|---:|---:|---:|---:|
| gray, 53 | +0.8209 | +0.5519 | +0.1249 | -2.9567 | 50.0% / 0.0% | 1/1 |
| gray, 72 | +0.1429 | -0.0319 | +0.0000 | +0.2299 | 0.0% / 0.0% | 1/1 |
| natural, 53 | +0.3935 [+0.3395, +0.4481] | +0.2569 [+0.2156, +0.2987] | +0.1557 [+0.1167, +0.1985] | -0.7295 [-0.8528, -0.6091] | 8.7% / 1.8% | 45/46 |
| natural, 72 | -0.0057 [-0.0555, +0.0456] | +0.0118 [-0.0204, +0.0428] | -0.0101 [-0.0322, +0.0111] | -0.0076 [-0.1248, +0.1135] | 0.8% / 0.0% | 23/46 |

Gray results summarize four cells on a single image. Natural results measure responses to inserted gratings, with no test of naturally occurring stripe content. [4000:5000] stayed sealed.
