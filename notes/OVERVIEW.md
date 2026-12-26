# Overview: start here

One page covering what the project has shown, what is open, and where everything lives. It was written on 2026-12-08 from the dashboard, the status page, the research log and the saved scores. The detailed pages below stay as they were, because hundreds of evidence links point into them.

## The question

How does a pretrained SSDLite320-MobileNetV3 detector compute a box? The aim is to understand it well enough to predict what happens when an input or an internal activation changes, and later to check whether the same mechanisms appear in other CNN detectors (FCOS, YOLO).

## What is established (registered tests, frozen before scoring)

| Claim | Test | Evidence |
|---|---|---|
| Channel 229 widens the tall type-5 anchor at level 0. Its post-ReLU6 value times the fixed readout reproduces the width change to 7.5e−7 | exact replay | [STATUS checkpoint](STATUS.md#current-checkpoint) |
| Inputs 53 and 72 are 229's main positive drivers. A corrected three-channel shortlist predicts width better than direction-only: MAE 0.790 against 1.001, a difference of −0.210 [−0.224, −0.198], better in every image | fresh slice [3000:3200], 7,669 pairs | [summary](../research/audit/shortlist_fresh_v1_summary.md) |
| Adding input changes before ReLU6 predicts 229 far better than adding their separate effects (ratio 0.060, frozen bar 0.15) | frozen test, 1,905 pairs | [summary](../research/audit/channel229_hinge_v1_summary.md) |
| Normalized cancellation flags sign reversals better than magnitude: +10.6 points [+4.2, +17.1] | frozen test | [summary](../research/audit/cancellation_frozen_v1_summary.md) |
| A fixed six-channel early replay recovers 95.1% [94.4, 95.8] of the phase effect on MOT17 video | frozen transfer, 13 sequences | [score](../research/audit/phase_runs/phase_mot_transfer__mot_v1/score.json) |
| FCOS: a locked 1.2× resize lifts 35.3% [27.4, 42.8] of low-confidence person matches, for a net +30 confident true positives | 300 registered images | [report](../research/audit/fcos_aug/evaluation__v1/report.md) |
| A single-anchor +1.5 person-logit oracle recovers 28 of 29 small person misses | fresh slice [3200:4000] | [summary](../research/audit/rome_fresh_v1_summary.md) |
| Reference-aware hinge steering lowers width MSE by 3.04% [1.54, 4.97], replicated at 0.91% | registered pairs | STATUS (the score files are local only) |

## Exploratory results that shape the current direction

These are labelled development or exploratory engineering: the images were seen before.

- **Surround fine detail drives input 72 near people.**
  - Ring low-pass against a matched coarse edit: −0.053 [−0.070, −0.038] on an image-disjoint test; on intact person images, D72 −0.037 [−0.056, −0.019].
  - Restoring input 72 undid only about 27% of 229's gate change in the intact-person run.
  - Neither 229's width term nor the full-head width responded clearly.
  - Evidence: [cue test](../research/audit/phase_runs/phase_229_cue_rounds/test__v1/score.json) · [intact person](../research/audit/phase_runs/phase_229_intact_person/run__v1/score.json)
- **Early layers.** The phase error is localized to the stem and block 1. Background mixing is localized to blocks 2–3. Depthwise ReLUs explain most of the dose curvature in blocks 4–6. See STATUS.
- **Editing and steering.** Late head edits move boxes most (+0.066 against +0.013 for early edits). Better boxes exist on transformed views (oracle +0.068 IoU), but no rule tried so far selects them. See the [dashboard](DASHBOARD.md).

## The main gap, and the study that addresses it

The project knows channel 229 in great detail. It doesn't yet know which channels carry each output overall, so it can't say how much of width 229 controls. [`head_channel_map`](../research/phase_protocols/head_channel_map.md) measures that:
- every head level, anchor type, box offset and the person logit;
- each channel's exact share of output variance;
- pooled and within-image views;
- split-half stability;
- a frozen reading of 229's share.

The next circuit target should come from that map.

**Proposed order.** The full plan, with gates and parked threads, is in [FOCUS.md](FOCUS.md).
1. Run `head_channel_map` (smoke, then the run).
2. Trace the top width channels upstream with patching.
3. Confirm on a fresh registered cohort: COCO train2017 outside the dissection subset, or an unseen dataset such as Open Images.

## Parked

- Cross-view box selection: IoU-Net is queued.
- The FCOS person/context factorial: compositing problems.
- Weight-space editing against fine-tuning: edits changed AP by about 0.001.

These belong to a detector-editing write-up, not the mechanism paper.

## Where things are

| Need | File |
|---|---|
| The research question, milestones and what is parked | [FOCUS.md](FOCUS.md) |
| Current thread, latest result, next decisions | [DASHBOARD.md](DASHBOARD.md) |
| Every result with full numbers (the evidence ledger) | [STATUS.md](STATUS.md) |
| Why each decision was made; the handoff checklist | [RESEARCH_LOG.md](RESEARCH_LOG.md) |
| Environment, data, reserved COCO slices, commands | [REPRODUCIBILITY.md](REPRODUCIBILITY.md) |
| Results being collected for the main-track paper | [SOURCE_MAP.md](../paper/ssdlite/main_track/SOURCE_MAP.md) |
| Reading queues | [READING_QUEUES.md](../research/papers/READING_QUEUES.md) |
| Historical only (28–29 Nov) | [PROGRESS.md](PROGRESS.md), [research_track.md](research_track.md) |

## Repository rules (from 2026-12-08)

- **Commit** protocols, runners, specs, frozen configs, manifests, `score.json`, summaries and reports.
- **Keep local** raw per-row artifacts: `*.npz`, `*.gz`, `rows*.json`, `records*.json`, `registration.json` and `detections_*.json` under `research/audit/` are ignored. Files tracked earlier stay tracked; history was not rewritten.
- **Keep a file local if it's over about 5 MB,** even when no rule catches it. Summarize it in a small JSON instead.

**Known gap.** On 2026-12-08, about 190 of the 556 relative links in the notes pointed to files that aren't in the repository.
- **PDFs:** some are deliberately local, such as the study guides.
- **Study files never pushed:**
  - the `phase_view_*`, `phase_site_leverage*` and `phase_hinge_*` scores and protocols;
  - shared modules that recent runners import: `phase_gate_predict.py`, `run_lock.py`, `phase_229_polysemantic_split.py`, `phase_229_cue_gratings.py`.

Until the protocols, small scores and shared modules are pushed from the working copy, a fresh clone can't rerun the recent studies.
