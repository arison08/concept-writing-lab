# Tracing Vision Circuits

Mechanistic experiments on how vision models turn image changes into detection and localization decisions. The current work traces how a pretrained SSDLite detector computes a box. The project grew out of a Weight Space Programming replication in MinAtar.

**Start with the [overview](notes/OVERVIEW.md)**: one page on what is established, what is open and where everything lives. [Research status](notes/STATUS.md) holds the full evidence. Read [Reproducibility](notes/REPRODUCIBILITY.md) for environments, data, commands, and exact image splits. The [study guide](notes/Understanding-Our-Detector-Study-Guide-Updated.pdf) teaches detector mechanics, channel 229, intervention design, and scientific interpretation. The [notes index](notes/INDEX.md#individual-concept-pdfs) links the individual topic PDFs.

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

The detector work now has a tested local mechanism. Under fixed-anchor swaps, adding the effects of inputs 53 and 72 before ReLU6 predicts channel 229's contribution to the tall type-5 anchor's width. Other channels can outweigh that contribution and reverse the full head's response. The [research handbook](notes/handbook/00-start-here.pdf) walks through the mechanism, the evidence, and the open questions.

The project uses local data and pretrained checkpoints. The repository includes numerical evidence and compact MinAtar policy tensors. COCO images and derived crop grids, MOT17 data, environment directories, and trained detector or SAE checkpoints stay local. See [provenance](notes/REPRODUCIBILITY.md#provenance).
