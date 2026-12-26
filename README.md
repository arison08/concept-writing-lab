# Tracing Vision Circuits

**Aryan Sinha** · Independent research in computer vision

Can we add a class to an ordinary pretrained detector without optimizer steps while keeping every existing detection unchanged? The project began with a MinAtar weight-space programming replication, traced how SSDLite and FCOS compute detections, and now studies direct class addition in YOLO.

## Discovery Engine

**[Discovery Engine](showcase/discovery-engine/README.md)** · Evolution beat random search on two synthetic tasks, yet 85 of 91 passing selections across the larger-budget runs showed signs of shortcuts. Explore the results by seed and see why V3 is on hold.

[View the 640 checkpoint results](showcase/discovery-engine/v2-seeds.csv) · [Main study](showcase/discovery-engine/m1__report.json) · [Transfer study](showcase/discovery-engine/m1t__transfer_report.json)

## Detector research

**Start with [Research status](notes/STATUS.md)** for the current claims, evidence, and next experiment. Read [Reproducibility](notes/REPRODUCIBILITY.md) for environments, data, commands, and exact image splits. The [notes index](notes/INDEX.md#individual-concept-pdfs) links the individual topic PDFs.

| Directory | Contents |
|---|---|
| [breakout_replication](breakout_replication/README.md) | Local MinAtar harness, replication runs, published reference and report |
| [detector](detector/) | COCO evaluation, probes, channel ranking, dissection, and edit searches |
| [research](research/) | Mechanistic experiments and their upstream trace |
| [research/audit](research/audit/) | Fixed-anchor, gate, donor, and boundary results with per-example records and summaries |
| [comparison](comparison/) | Fine-tuning comparison code |
| [tracking](tracking/) | Exploratory SORT-style and ByteTrack-style trackers |
| [notes](notes/INDEX.md) | Research handoff, methodology, reports, and learning materials |
| [skills](skills/) | Versioned continuation workflows for detector and Breakout work |

The detector work now has a tested local mechanism. Under fixed-anchor swaps, adding the effects of inputs 53 and 72 before ReLU6 predicts channel 229's contribution to the tall type-5 anchor's width. Other channels can outweigh that contribution and reverse the full head's response. The [research handbook](notes/handbook/00-start-here.html) walks through the mechanism, the evidence, and the open questions.

The project uses local data and pretrained checkpoints. The repository includes numerical evidence and compact MinAtar policy tensors. COCO images and derived crop grids, MOT17 data, environment directories, and trained detector or SAE checkpoints stay local. See [provenance](notes/REPRODUCIBILITY.md#provenance).
