# Concept Writing Lab

**[Discovery Engine](https://arison08.github.io/concept-writing-lab/#discovery)** · [Manuscript (PDF)](https://arison08.github.io/concept-writing-lab/manuscript.pdf) · [Reproduce V2](https://github.com/arison08/concept-writing-lab/blob/master/showcase/discovery-engine/REPRODUCE.md) · [Continuum](https://github.com/arison08/continuum)

**Aryan Sinha** · Independent research in computer vision

Can we add a class to an ordinary pretrained detector without optimizer steps while keeping every existing detection unchanged? The project began with a MinAtar weight-space programming replication, traced how SSDLite and FCOS compute detections, and now studies direct class addition in YOLO.

## Follow the research

**[Research site](https://arison08.github.io/concept-writing-lab/)** · [Discovery Engine](https://arison08.github.io/concept-writing-lab/#discovery) · [Methods and limitations](https://arison08.github.io/concept-writing-lab/results.html) · [My research decisions](showcase/DECISIONS.md)

I started with [a Breakout policy](breakout_replication/README.md) whose weights were specified directly. A detector presented a harder question. How could I add one capability and keep the behaviour that already worked?

| Stage | What I learned |
|---|---|
| [SSDLite](research/audit/channel229_hinge_v1_summary.md) | I could explain one channel’s contribution to a box width. Other channels could reverse the overall change. |
| [FCOS](research/audit/fcos_aug/evaluation__v1/report.md) | A resize recovered 53 of 150 low-confidence matches. Some previously confident detections disappeared. |
| [YOLO ranking study](showcase/README.md) | Shuffling labels reproduced most of the improvement from changing where the classifier looked. |
| [Discovery Engine](showcase/discovery-engine/README.md) | Separate checks flagged 85 of 91 passing selections as possible shortcuts on two synthetic tasks. |

The site also covers two related projects. **YOLO class addition** measures what a fitted classifier can do with frozen detector features. **Continuum** asks how to trust a computation shared between a phone and laptop. Open `docs/index.html` locally to use both interactive charts.

## Start here

- **[Discovery Engine](showcase/discovery-engine/README.md)** · Explore the results by seed. The [V3 recognition](notes/DISCOVERY_ENGINE_V3_RECOGNITION_S1.md) and [search](notes/DISCOVERY_ENGINE_V3_SEARCH_S1.md) follow-ups are complete. Neither primary search comparison passed.
- **[Case study and evidence](showcase/README.md)** · Why a ten-point gain in a YOLO ranking test did not justify adopting the change. Includes a small table you can check without model weights or photos.
- **[My research decisions](showcase/DECISIONS.md)** · How I chose the evaluation data, set the goal and prioritized experiments.
- **[Research dashboard](notes/DASHBOARD.md)** · Current threads, with detailed [status](notes/STATUS.md) and [reproducibility notes](notes/REPRODUCIBILITY.md) for data, environments and exact splits.

The broader goal remains open. The YOLO case study uses fitted probes to investigate what goes wrong when a detector searches a whole image. A successful method would have to add a new class from a few examples without optimization, while preserving existing outputs exactly.

## Repository map

| Directory | Contents |
|---|---|
| [showcase](showcase/) | A short research case study, a decision record and 64 fold summaries |
| [breakout_replication](breakout_replication/README.md) | Local MinAtar harness, replication runs, published reference and report |
| [detector](detector/) | COCO evaluation, probes, channel ranking, dissection, and edit searches |
| [research](research/) | Mechanistic experiments and their upstream trace |
| [research/audit](research/audit/) | Fixed-anchor, gate, donor, and boundary results with per-example records and summaries |
| [comparison](comparison/) | Fine-tuning comparison code |
| [tracking](tracking/) | Exploratory SORT-style and ByteTrack-style trackers |
| [notes](notes/INDEX.md) | Research handoff, methodology, reports, and learning materials |
| [skills](skills/) | Versioned continuation workflows for detector and Breakout work |

## Earlier work on SSDLite

Under fixed-anchor swaps, adding the effects of inputs 53 and 72 before ReLU6 predicts channel 229's contribution to the tall type-5 anchor's width. Other channels can outweigh that contribution and reverse the full head's response. The [research handbook](notes/handbook/00-start-here.html) walks through the mechanism, the evidence and the open questions.

## Research materials

The [study guide index](notes/INDEX.md#individual-concept-pdfs) lists individual topics. The full local workspace also includes PDF exports and three planning documents under `notes/` — `RESEARCH_GOAL.md`, `RD_REVIEW_2026-12-15.md` and `RESEARCH_DIRECTION_2026-12-15.md`.

The project uses local data and pretrained checkpoints. The repository includes numerical evidence and compact MinAtar policy tensors. COCO images and derived crop grids, MOT17 data, environment directories, and trained detector or SAE checkpoints stay local. See [provenance](notes/REPRODUCIBILITY.md#provenance).
