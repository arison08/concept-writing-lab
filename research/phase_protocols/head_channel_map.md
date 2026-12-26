# head_channel_map: which channels carry each SSDLite head output?

Runner: `research/head_channel_map.py`. Outputs: `research/audit/phase_runs/head_channel_map/` only.

**Milestone: M1** ([FOCUS.md](../../notes/FOCUS.md)).

**Status: protocol fixed 2026-12-08, before any smoke or run.**

**Label: exploratory engineering.** The tuning slice has been studied before. The map is descriptive. Any channel it nominates for a circuit claim still needs a registered test on unused images.

## Why this test

The channel-229 thread explains one channel almost to the pixel. It never measured how much of the type-5 width output 229 carries compared with the other 671 channels. The cue studies moved 229's own width term (Δw229 −0.095 in `phase_229_intact_person`), but the full-head width barely moved. That is expected if 229 carries a small share of width, or if other channels compensate. This study measures the share directly, for every output of every head level, so the next circuit target is chosen from the map instead of by ranking a single channel.

## What is exact here

- Each head level is a depthwise 3 × 3 conv + BN + ReLU6, followed by a 1 × 1 readout. So every output is exactly `Y_o = Σ_c W[o,c]·post_c + b_o`, and channel c's direct contribution is `W[o,c]·post_c`.
- The depthwise conv mixes space only, so head channel c depends only on backbone feature channel c. A head-channel share is therefore the share of that backbone channel's pathway through the head.
- Y is reconstructed in float64 from the real post-ReLU6 activations. It must match the real modules (tolerance below). Shares are computed on the reconstruction, so they sum to 1 exactly.

## Cohort

COCO val2017 tuning slice `[0:500]` (sorted IDs, `random.Random(0)` shuffle). This is all 500 images, including images without annotations, which contribute only to the `all` stratum. Halves for the stability check: even positions → A, odd positions → B. The sealed reserves `[500:1500]`, `[1500:2500]` and `[4000:5000]` are never read.

**Smoke.** The first 4 tuning images.

## Outputs and strata

**Outputs.** For each of the 6 head levels and 6 anchor types:
- the regression offsets dx, dy, dw, dh;
- the person logit (classification head, class 1).

**Strata (per anchor, per cell).**
- `all`: every cell of the level's grid.
- `matched_person`: anchors that torchvision's own `proposal_matcher` (the SSD training matcher: IoU ≥ 0.5, plus each annotation's best anchor) assigns to a non-crowd person annotation.
- `matched_other`: the same, for any other category.

## Measures (per output × stratum)

| Measure | Definition | Reading |
|---|---|---|
| Pooled share | `W[o,c]·Cov(post_c, Y_o) / Var(Y_o)` over all cells. Sums to 1 over channels | how much of the output's variation channel c carries. It can be negative when c cancels the rest |
| Within-image share | the same, after removing each image's mean | variation inside a photo, not between photos |
| Magnitude share | `|W[o,c]|·mean(post_c) / Σ` | how large c's term is on average, whether or not it varies |
| k50, k80 | the fewest top channels whose pooled shares reach 0.5 / 0.8 | how concentrated the output is |
| Split stability | Spearman ρ of the pooled shares between halves A and B; top-10 overlap | whether the ranking is a property of the network or of these images |

Every output gets its top 10 channels under each measure. At level 0, channels 229, 173 and 43 also get their share and rank.

## Primary (frozen)

**Quantity.** Channel 229's pooled share of level-0, type-5 encoded width (readout row 22), in the `all` and `matched_person` strata. Image-bootstrap 95% interval: 2,000 replicates, seed 20261208, resampling whole images. A rank interval is reported too.

**Reading (on the `all` stratum interval).**
- `minor_lever`: upper bound < 0.05. 229 is a real mechanism but a small part of width. The next circuit target is the top-ranked width channels, not 229's inputs.
- `major_lever`: lower bound ≥ 0.20. 229 carries much of width. The weak full-head response in the cue studies then points to compensation by other channels, and the next test is that compensation.
- `intermediate`: anything else. Report it, and take the top channels from the map alongside 229.

The `matched_person` result is reported with the same reading and is secondary.

**Stability (secondary).** The map is called stable for an output when split ρ ≥ 0.8. Outputs below that are reported as image-dependent.

## Checks (any failure → the run stops, no score)

- **Ordering:** the per-level outputs, flattened as (H, W, A, K), equal `model.head(features)` within 1e−5. This also validates the anchor order used for matching.
- **Explicit reconstruction:** Σ_c W·post + b equals the real readout within 1e−4, on every cell of every image.
- **Share sum:** every defined output's pooled shares sum to 1 within 1e−9.
- **Planted table:** one channel carries all the variance, so its share is 1 and the others are 0, within 1e−9.
- **Run guard:** the run refuses unless the smoke passed with identical runner and protocol hashes, and it never overwrites a tag.

## Not in scope

- Indirect effects through the backbone, which need patching. They are the follow-up for the channels this map ranks highest.
- Per-object-size strata.
- Causal ablations beyond the head. At the readout, mean-ablating a channel changes the output by exactly its centred contribution, so that adds nothing here.

## Commands

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/run_lock.py --out research/audit/phase_runs/head_channel_map --log research/audit/phase_runs/head_channel_map/smoke__v1.log -- .venv/bin/python research/head_channel_map.py smoke --tag v1
.venv/bin/python research/run_lock.py --out research/audit/phase_runs/head_channel_map --log research/audit/phase_runs/head_channel_map/run__v1.log -- .venv/bin/python research/head_channel_map.py run --smoke research/audit/phase_runs/head_channel_map/smoke__v1.json --tag v1
```

`run__v1/score.json` and `report.md` are small and tracked. `channel_shares.npz` holds every channel's shares and stays local (see `.gitignore`).
