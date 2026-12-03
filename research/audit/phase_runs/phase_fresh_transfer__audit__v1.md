# Image audit for the fresh-image phase transfer (v1)

- Candidate slice [500:1500], scanned in shuffle order through position 755. Slice order reproduces the recorded hashes (confirmation True, sealed True). [4000:5000] stays sealed.
- Explicit exclusion lists: far_background_discovery_and_validation 92, input72_newimage_frozen_v1 100, pixel_width_group_audits 100, phase_run_manifests 92.
- Scan: 5271 text files, 872 npz files, 4 top-level files; unreadable 0. 674 files mention 233 IDs of the candidate slice.
- Rejected before reaching 46: 210 ({'input72_newimage_frozen_v1': 100, 'record_hit': 210, 'pixel_width_group_audits': 100}).
- Chosen: 46 IDs, SHA-256 5b1c5b285b6c4e0e21b73ebb1661397375df77fbaada541079f3c45fec3f94d9.

## Final image IDs

149622, 385029, 323263, 250205, 485480, 351362, 315187, 308545, 214192, 166664, 313130, 133778, 192904, 416885, 142790, 252216, 521956, 74733, 542776, 125072, 186345, 297830, 530820, 205333, 432085, 322429, 23023, 98839, 172649, 348012, 557916, 116068, 226130, 562197, 292024, 522393, 357941, 197004, 136772, 84664, 330790, 56288, 455219, 357459, 425361, 491366

## Exposure

- **slice level**: original held-out detector test (baseline AP; AP of the channel-146 x1.5 edit; CPU AP rerun). Those runs pushed every image of the slice through the unedited and edited detectors and saved only aggregate AP.
- **later new image draws**: input72_newimage (100 IDs) and pixel_width_group (100 IDs) drew from the same slice; both lists are excluded explicitly and by the scan.
- **pending heldout scoring**: Box-edit and small-object protocols name [500:1500] as their held-out set with scoring pending. This test fits nothing to these images and chooses no edit; it measures channel 229's gate under grating stimuli.
- **checkpoint**: torchvision SSDLite320_MobileNet_V3_Large COCO_V1, trained on train2017; val2017 is its standard evaluation set.
- **this study**: No phase stimulus, channel restoration or ReLU-switching replay has been run on these images, by the scan.

## What the audit covers

Text-like files (including gzip) under /home/aryan/Repos/wsp-replication/research, /home/aryan/Repos/wsp-replication/detector, /home/aryan/Repos/wsp-replication/comparison, /home/aryan/Repos/wsp-replication/tracking, /home/aryan/Repos/wsp-replication/harness, /home/aryan/Repos/wsp-replication/notes, /home/aryan/Repos/wsp-replication/skills, /home/aryan/Repos/wsp-replication/breakout_replication, /home/aryan/Projects/weight-space-programming, /home/aryan/Repos/wsp-replication/lm_understand-logs, /home/aryan/Repos/wsp-replication/.agents, /home/aryan/Repos/wsp-replication/.claude, /home/aryan/Repos/wsp-replication/.codex, top-level repository files, and integer ID-keyed arrays in .npz files, with the strict rule of rome_fresh_confirm, a broad standalone-integer rule and file names. Not covered: .pt checkpoints, raster images, PDFs, EPUB and DOCX archives, conversation transcripts outside the repository, other machines, runs that saved only aggregate AP, and how torchvision chose the checkpoint.

## Files that mention candidate-slice IDs (top 60)

| File | IDs |
|---|---:|
| `research/audit/input72_newimage/audit__v1.json` | 200 |
| `research/audit/input72_newimage/audit__v2.json` | 200 |
| `research/audit/input72_newimage/frozen__v1.json` | 200 |
| `research/audit/input72_newimage/gate__v1/manifest.json` | 200 |
| `research/audit/input72_newimage/measure__v1/manifest.json` | 200 |
| `research/audit/natural_surround_runs/input72_pixel_width/transfer__v1/manifest.json` | 200 |
| `research/audit/pixel_width_group/audit__v1.json` | 200 |
| `research/audit/pixel_width_group/manifest__v1.json` | 200 |
| `research/audit/channel229_hinge_v1.json` | 29 |
| `research/audit/input72_newimage/score__v1.json` | 18 |
| `research/audit/rome_fresh_v1.json` | 10 |
| `research/audit/anchor_occlusion_pilot.json` | 8 |
| `research/audit/rome_edit_tune_tune_v1.json` | 8 |
| `research/audit/channel229_hinge_discovery_smoke.json` | 6 |
| `research/audit/rome_feasibility_tune_v1.json` | 6 |
| `research/audit/input72_box_nms/plan__v1.json` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_104455.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_105249.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_105335.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_110282.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_111951.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_119365.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_129416.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_131379.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_134722.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_137294.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_142324.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_150265.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_173033.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_176778.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_180792.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_183246.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_183500.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_18837.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_192964.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_201072.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_205105.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_210032.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_213035.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_215245.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_222863.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_248810.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_25986.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_284296.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_291551.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_293804.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_294695.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_303908.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_308476.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_309678.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_323571.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_32610.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_327592.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_32861.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_333956.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_334977.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_346638.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_356432.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_360393.json.gz` | 3 |
| `research/audit/input72_newimage/gate__v1/shards/image_360564.json.gz` | 3 |
