# Research focus (from 2026-12-08)

The project has grown in at least five directions: the channel-229 mechanism, early-layer phase, FCOS, detector editing and steering, and cross-view box selection. Each produced results, but together they don't add up to one claim. This page fixes **one question, one path of milestones, and rules for what to do with everything else**. A new study starts only if it advances the current milestone.

This page is a proposal. Change it deliberately, by editing it with a dated note, not by drifting.

## The one question

**How does a CNN detector compute a box, traced from pixels to a box offset, well enough to predict it on images it hasn't seen?**

- **Model:** SSDLite320-MobileNetV3. FCOS comes only at the universality step.
- **Output:** level-0 box regression for people, starting with width, the output the project already knows best.
- **Standard of evidence:** a circuit counts once it is pre-registered, beats matched random graphs, holds both within and between images, and is confirmed on a fresh registered cohort.

## Milestones (in order; each has a gate)

| # | Milestone | Study | Gate to move on | Existing work it uses |
|---|---|---|---|---|
| **M1** | **Map:** which channels carry each head output | [`head_channel_map`](../research/phase_protocols/head_channel_map.md) (built, smoke pending) | Run scored with checks passing. Read 229's share: `minor_lever`, `intermediate` or `major_lever`. Width map stable across halves (ρ ≥ 0.8) | — |
| **M2** | **Circuit:** a pruned graph for level-0 person width | ACDC-style graph over the top width channels from M1 and their block inputs (dashboard item 3) | On separate images: pooled R² ≥ 0.8 **and** within-image R² reported, beats equal-size random graphs, restoring the removed edges recovers the response | `phase_circuit_search`, the 31-edge width graph, Track 1a (channel choice matters more than wiring) |
| **M3** | **Features:** what each circuit node responds to | Activation atlas + controlled stimuli, **only for M2's nodes** | Every node has a stated cue, a stimulus that turns it on, and a matched control that doesn't | Cue rounds (ring fine detail → input 72), grating/phase engines, ring-edit stimuli |
| **M4** | **Confirmation** on unseen images | Frozen M2 graph + M3 cue predictions on a new registered cohort (COCO train2017 outside the dissection subset, or Open Images people) | Frozen criteria pass on that cohort | Cohort ledger, sealed-slice rules |
| **M5** | **Universality:** does the same structure appear in a second CNN detector? | The M1–M2 pipeline on FCOS (frozen GroupNorm at the last bbox-tower layer) | Same analysis, reported side by side, whatever the result | FCOS mechanism and tower-replay runs |
| **M6** | **Write-up** | Main-track paper from [SOURCE_MAP](../paper/ssdlite/main_track/SOURCE_MAP.md) | — | v7 workshop draft |

**How SOURCE_MAP's tracks fit:**
- **Track 1** (discovery against ranking) belongs to M2.
- **Track 2** (link-by-link pixel → width chain) belongs to M3.
- **Track 3** (prediction gain against controls) waits until M4 passes. It shows the mechanism is useful; it isn't a separate line.

## Where channel 229 fits

229 stays, as the worked example and the deepest single-node trace. How much more time it gets depends on M1:
- **`minor_lever`:** stop extending 229. Its story is finished as a case study. Effort moves to the channels M1 ranks highest.
- **`intermediate`:** 229 is one node of the M2 graph, given the same depth of study as the other nodes.
- **`major_lever`:** the open question is why the full head doesn't follow 229 (compensation). That becomes part of M2.

## Parked (keep the results, start no new studies until M4 passes)

| Thread | Why parked | Where it goes |
|---|---|---|
| Cross-view box selection, IoU-Net (dashboard item 2) | It improves boxes; it doesn't explain them | A separate detector-editing write-up |
| Editing and steering (ROME oracle, hinge steering, site leverage) | Same reason | The same write-up. Track 3 may reuse it after M4 |
| Weight-space programming against fine-tuning; tracking | The original goal, no longer the question | Historical (PROGRESS.md) |
| Renormalization-group grating study (dashboard item 4) | Not needed for any milestone | Reconsider at M3 only if a circuit node is a spatial-frequency detector |
| New detectors (RT-DETR, RF-DETR, YOLO) | CNN mechanism first | After M5 |

## Rules against drift

1. **Every protocol names its milestone** in its first lines, for example "Milestone: M2". If it can't, it goes to the parking lot below, not into a runner.
2. **Work-in-progress limit:** at most one study being built and one waiting for a run at any time.
3. **A surprising off-path result** gets one paragraph in STATUS and a parking-lot line. It changes the plan only if it blocks the current gate.
4. **Weekly check (5 minutes):** what moved the current milestone this week? If nothing, the next study must be the gate test itself.
5. **Pivot only at a gate.** If a gate fails, write the failure and the new plan here as a dated entry, then continue.

## Parking lot (one line each; no runners)

- Surround fine-detail cue: frequency sub-band and orientation (cue rounds left this open). Resume in M3 if input 72 is in the M2 graph.
- Why only about 27% of 229's gate drop comes back when input 72 is restored. Resume in M2 if 229 is a graph node.
- Level-1 head may be underpowered (3 pairs in 2 images at smoke). Use a larger cohort if M2 extends to level 1.

## Change log

- 2026-12-08: page created. Current milestone: **M1**.
