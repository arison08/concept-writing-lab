# Notes and reports

## Current research

- [Discovery Engine V3](../showcase/discovery-engine/V3.md) · recognition study underway, search study pending
- [YOLO case study](../showcase/README.md) · separating location choice from scoring, with [fold data](../showcase/folds.csv) and a [reproduction script](../showcase/check_folds.py)

- [Discovery Engine](../showcase/discovery-engine/README.md) · synthetic program search, worked examples, failure analysis and reproducible tables
- [Results by seed](../showcase/discovery-engine/v2-seeds.csv) · 320 searches, each recorded at two budgets

## Detector and replication archive

The following records describe earlier experiments. Their dates identify which results were available at each decision. The handbook is available in HTML. PDF titles below refer to local reading materials and exports.

- [Detector study overview](OVERVIEW.md) and [original milestone plan](FOCUS.md) · 8 December 2026
- [Global channel map](../research/phase_protocols/head_channel_map.md) and [detector microscope](../research/microscope/README.md) · from aggregate channel contributions to one head cell
- **[Detector dashboard](DASHBOARD.md)** · current thread, latest result, next decisions and paper status
- [Research log](RESEARCH_LOG.md) · dated decisions with evidence links, the entry template and the handoff checklist
- [Detector research status](STATUS.md)
- [Research paper queues and downloaded PDF inventory](../research/papers/READING_QUEUES.md)
- [Environment, data, reproducibility, and provenance](REPRODUCIBILITY.md)
- [SSDLite research handbook](handbook/00-start-here.html) · start page plus four chapters on detection, channel 229, testing, and the oracle-to-repair track, with the split ledger
- How an Object Detector Computes a Box, updated edition · 17-page guide with the latest validation and worked examples
- Original 12-page edition
- Fresh Astra Breakout follow-up
- Original Claude Experiment 5 report
- [Latest lesson and next experiment](research_track.md#6-from-one-channel-to-a-tested-circuit)
- [Detector research background](research_track.md) and [paper notes](../research/paper_notes.md)
- Detector concepts, tracking concepts, and older experiment explanations

[PROGRESS.md](PROGRESS.md), [QUEUE.md](../research/QUEUE.md), the earlier run PDFs, and the [archived Claude skill](archive/claude-detector-wsp-2026-11-29.md) capture earlier stages. Use the [dashboard](DASHBOARD.md) for run state and priorities and the status page for full results.

## Individual concept PDFs

These local extracts retain their page numbers from the updated guide. The online chapters cover [detector mechanics](handbook/01-how-ssdlite-makes-a-detection.html), [channel 229](handbook/02-tracing-channel-229.html), [experimental tests](handbook/03-testing-the-explanation.html) and [repair limits](handbook/04-why-oracle-recovery-did-not-become-a-repair.html).

- Detector pipeline and fixed anchors
- Box offsets, anchor shapes, IoU, and AP
- Channel 229, depthwise convolution, BatchNorm, and ReLU6
- Ablation, weight scaling, and local intervention
- Occlusion and activation patching
- Probes, dissection, sparse autoencoders, and visual cues
- Experiment design, controls, and uncertainty
- Worked exercises and answers
- Upstream tracing and 3×3 patch decomposition
- Competing paths and the three-channel shortlist
- Held-out validation, sign agreement, MAE, and residuals
- The direction-only baseline
- Residual correction and the next experiment
