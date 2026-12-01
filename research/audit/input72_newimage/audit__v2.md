# Image audit for the input 72 new-image test (v2)

Candidate slice [500:1500]: original held-out detector test (baseline AP; AP of the channel-146 x1.5 edit; CPU AP rerun).

- Slice order reproduces the recorded hashes: confirmation True, sealed True. [4000:5000] stays sealed: positions excluded by construction, IDs never written, no image opened.
- The 92 boundary-pilot images (46 scored + 46 discovery) sit at positions 2901–2999, outside the candidate slice; overlap with the chosen group: none.
- Scan: 1340 text files; skipped binaries by type {'.png': 942, '.npz': 432, '.pt': 3, '.pdf': 82, '.docx': 1, '.epub': 3}; unreadable 0. 11 files mention 33 IDs of the candidate slice (any rule); those IDs were rejected.
- Chosen: first 100 clean IDs in shuffle order (rejected before reaching 100: {'exposure_hit': 2, 'missing_file': 0}). SHA-256 of the list 26be21b8f5a88774.

## Exposure

- **slice level**: original held-out detector test (baseline AP; AP of the channel-146 x1.5 edit; CPU AP rerun). Those runs ran every image of the slice through the detector and saved only aggregate AP, so per-image records do not exist for them.
- **checkpoint**: torchvision SSDLite320_MobileNet_V3_Large COCO_V1 was trained on COCO train2017; val2017 is its standard evaluation set and may have informed the published checkpoint choice. No val2017 image was used to train it.
- **dissection and fine tune**: Dissection used a 5,000-image train2017 subset and the comparison fine-tune used train2017 images; COCO train and val IDs are disjoint.
- **this study**: No surround stimulus, SE clamp, activation patch or width readout has been run on these images, by the scan below.

## What the audit covers

Text-like files (incl. gzip) under research, detector, comparison, tracking, harness, notes, skills, breakout_replication and /home/aryan/Projects/weight-space-programming, with the strict rule of rome_fresh_confirm, a broad standalone-integer rule and file names, including HTML, SVG, shell, CSS and extensionless files. It does not cover binary arrays (npz, pt, raster images, PDFs, EPUB archives), runs whose per-image records were never saved (the AP evaluations), other machines, or how torchvision chose the checkpoint.

## Files that mention candidate-slice IDs (top 40 by count)

| File | IDs |
|---|---:|
| `research/audit/channel229_hinge_v1.json` | 29 |
| `research/audit/rome_fresh_v1.json` | 10 |
| `research/audit/anchor_occlusion_pilot.json` | 8 |
| `research/audit/rome_edit_tune_tune_v1.json` | 8 |
| `research/audit/channel229_hinge_discovery_smoke.json` | 6 |
| `research/audit/rome_feasibility_tune_v1.json` | 6 |
| `research/audit/anchor_occlusion_pilot_smoke.json` | 1 |
| `research/audit/rome_edit_tradeoff_tune_v1.json` | 1 |
| `research/audit/rome_edit_tune_smoke.json` | 1 |
| `research/audit/shortlist_fresh_v1_log.txt` | 1 |
| `breakout_replication/README.md` | 1 |
