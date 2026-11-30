# Orientation transfer (smoke_v1)

Fixed pilot orientations, 32 px period, matched 0.24 RMS contrast before blending.
Four new interior cells, four matched phases, circular tapered aperture.
Natural backgrounds are reused discovery images. The gray-aperture recipient is the patch control.
All differences are preferred minus orthogonal, with paired image-bootstrap intervals for natural contexts.

| Context and input | Upstream activation | 229 gate | Width via 229 | Full width | Opening rate, preferred / orthogonal | Positive activation images |
|---|---:|---:|---:|---:|---:|---:|
| gray, 53 | +0.8209 | +0.5519 | +0.1249 | -2.9567 | 50.0% / 0.0% | 1/1 |
| gray, 72 | +0.1429 | -0.0319 | +0.0000 | +0.2299 | 0.0% / 0.0% | 1/1 |
| natural, 53 | +0.5261 [+0.4526, +0.5996] | +0.3811 [+0.3255, +0.4367] | +0.1691 [+0.1021, +0.2361] | -1.2426 [-1.4772, -1.0080] | 0.0% / 0.0% | 2/2 |
| natural, 72 | +0.2766 [+0.1683, +0.3850] | -0.1992 [-0.2312, -0.1672] | -0.1453 [-0.2350, -0.0557] | +0.7389 [+0.3176, +1.1602] | 0.0% / 0.0% | 2/2 |

Gray results summarize four cells on a single image. Natural results measure responses to inserted gratings, with no test of naturally occurring stripe content. [4000:5000] stayed sealed.
