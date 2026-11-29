# Weight-space programming and detector interpretability

Private research workspace for replicating tool-free weight writing in MinAtar and understanding how a pretrained SSDLite detector computes a box.

**Start with [Research status](notes/STATUS.md)** for the current claims, evidence, and next experiment. Read [Reproducibility](notes/REPRODUCIBILITY.md) for environments, data, commands, and exact image splits. The [study guide](notes/Understanding-Our-Detector-Study-Guide.pdf) teaches detector mechanics, channel 229, intervention design, and scientific interpretation. Its worked examples predate some later pilots, which are recorded in the status page.

| Directory | Contents |
|---|---|
| [breakout_replication](breakout_replication/README.md) | Local MinAtar harness, Claude run, fresh Astra runs, published reference, and replication report |
| [detector](detector/) | COCO evaluation, probes, channel ranking, dissection, and edit searches |
| [research](research/) | Mechanistic experiments and their upstream trace |
| [research/audit](research/audit/) | Fixed-anchor, gate, donor, and boundary results with per-example records and summaries |
| [comparison](comparison/) | Fine-tuning comparison code |
| [tracking](tracking/) | Exploratory SORT-style and ByteTrack-style trackers |
| [notes](notes/INDEX.md) | Research handoff, methodology, reports, and learning materials |
| [skills](skills/) | Versioned continuation workflows for detector and Breakout work |

The latest detector result is an exact local readout path. Channel 229 is filtered over a 3×3 neighborhood, passed through ReLU6, and read most strongly by the first regression head’s tall type-5 anchor. The visual cue driving the channel remains open. The next planned experiment traces the backbone inputs to channel 229.

The project uses local data and pretrained checkpoints. The repository includes numerical evidence and compact MinAtar policy tensors. COCO images and derived crop grids, MOT17 data, environment directories, and trained detector or SAE checkpoints stay local. See [provenance](notes/REPRODUCIBILITY.md#provenance).
