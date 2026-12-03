# SSDLite confirmation registration audit (retrospective_v1)

| Slice | Status | Role | Person images | With record hits | Explicit exclusions | Clean |
|---|---|---|---:|---:|---:|---:|
| [0:500] | forbidden | tuning slice: the 384 px comparison and the lock were made on these images |  |  |  |  |
| [500:1500] | forbidden | original held-out detector test: pending SSDLite held-out scoring (input72 box-edit and small-object protocols); the FCOS confirmation also registered 300 of its person images |  |  |  |  |
| [1500:2500] | forbidden | independent detector audit reserve |  |  |  |  |
| [2500:2600] | used | fixed-anchor group ablation (SSDLite channel ablations scored per image) | 55 | 53 | 0 | 2 |
| [2600:2700] | used | occlusion and patching pilot | 58 | 58 | 0 | 0 |
| [2700:2800] | used | height-donor pilot | 51 | 51 | 0 | 0 |
| [2800:2900] | used | foreground cue discovery and validation | 54 | 54 | 0 | 0 |
| [2900:3000] | used | boundary pilot; the far-background validation half is reserved and excluded explicitly | 52 | 52 | 50 | 0 |
| [3000:3200] | used | fresh shortlist test (SSDLite joint 53/72 swaps on every image); marked used | 101 | 101 | 0 | 0 |
| [3200:4000] | used | ROME confirmation: SSDLite person / L0 tall small-miss target and +1.5 oracle boost; marked used | 446 | 446 | 0 | 0 |
| [4000:5000] | forbidden | sealed for the fitted rank-one edit evaluation |  |  |  |  |

**Result:** registered 300 images
