# Source map for the SSDLite main-track revision (in progress; no manuscript yet)

The v7 workshop draft (`paper/ssdlite/latex_v7_circuit/`) is unchanged. This map records each result as it arrives, so that the main-track revision can be written from artifacts. Program and decision rules: `research/phase_protocols/ssdlite_extension_program.md`. Paths are repository-relative; `R` = `research/audit/phase_runs/`.

## Planned figures (one per track)

| Figure | Generator | Data | Status |
|---|---|---|---|
| Track 1: discovery against ranking | `figures/make_track_figures.py::track1` → `figures/fig_track1.tex` | `R/circuit_generality/edge_ranking_audit__v1/audit.json`. All 110 rewirings are recomputed from the saved tables and checked against its min, median and max. Rediscovery panels come from `R/circuit_generality/{l0t4,l1}_evaluation__*/score.json`. | 1a panel built; rediscovery panels pending |
| Track 2: link-by-link chain | same script (built when the score exists) | `R/pixel_width_chain/run__v1/score.json` | pending: full run |
| Track 3: prediction gain against controls | same script | `R/natural_width_error/predict__v1/prediction.json` | pending: development prediction |

## Results so far

### What drives input 72 in natural patches

The development rounds tested which surround information drives input 72 near a person. The mid-band prediction failed. Removing fine detail from the cell's 40–120 px ring reduced input 72 more than a matched edit beyond 120 px in the second round. The image-disjoint test then fixed the ring, the native fine-detail threshold, cell eligibility, and the restoration rule before scoring. See the [protocol](../../../research/phase_protocols/phase_229_cue_rounds.md) and [test specification](../../../research/phase_protocols/phase_229_cue_rounds/test1.json).

On 217 initially open, input-72-dominant cells in 114 previously exposed images, the ring low-pass reduced input 72's contribution by 0.053 more than the energy-matched coarse edit (95% image-bootstrap interval 0.038–0.070). Cells with greater native ring fine detail lost 0.062 more input-72 drive [0.030, 0.095]. Restoring input 72 undid an estimated 86% [53%, 238%] of the mean preactivation decrease. The wide interval limits quantitative interpretation. Channel 229's width contribution showed no clear change, and restoring input 72 recovered little of the full-head width effect. The tested cue accounts for a conditional upstream response. Its frequency sub-band and orientation remain open. [Round 1](../../../research/audit/phase_runs/phase_229_cue_rounds/round1__v1/score.json) · [Round 2](../../../research/audit/phase_runs/phase_229_cue_rounds/round2__v1/score.json) · [Test score](../../../research/audit/phase_runs/phase_229_cue_rounds/test__v1/score.json)

### Track 1a: same-channel, same-budget controls (records only, post hoc)

Source: `R/circuit_generality/edge_ranking_audit__v1/{audit.json,report.md}`. Parity with the saved scores and the 200 frozen random graphs passed.

| Claim | Values (original / confirmation) | Key in `audit.json` |
|---|---|---|
| Within the frozen 11 channels, contribution-ranked trimming picks exactly the frozen wiring | difference 0.0000 / 0.0000 | `cohorts.*.same_channels_ranked` |
| The best of the other 109 sender-matched rewirings is a near-tie | pooled R² 0.957 / 0.958; frozen minus best −0.0027 / −0.0037, both intervals inside ±0.01 | `cohorts.*.same_channels_family.best_alternative_*` |
| Wiring still matters within the channels | rewiring range 0.691–0.957 / 0.721–0.958; frozen ranks 3rd / 10th of 110 | `cohorts.*.same_channels_family` |
| Choosing channels by contribution falls short at the same 31-edge budget | 0.882 / 0.884; frozen minus ranked +0.072 [0.065, 0.080] / +0.070 [0.063, 0.080], material | `cohorts.*.free_channels_ranked` |
| The ranked set shares 10 of the 11 channels | — | `free_vs_frozen_channel_overlap` |
| Magnitude-matched with all 33 edges | 0.912 / 0.914; frozen minus it +0.042 / +0.040, material | `cohorts.*.magnitude_matched_33` |

**Reading.** Inside a fixed channel set, simple ranking suffices; the frozen graph's advantage comes from which channels it keeps. One channel substitution relative to the contribution ranking accounts for most of the 0.07 gap: the frozen graph keeps 135, the ranking keeps 653. The evidence class is post hoc, on previously scored cohorts.

### Smokes (instruments only, not results)

- **Track 1b:** `R/circuit_generality/rediscovery_smoke__v1.json`. Type-4 tables recovered bitwise. The level-1 engine matches the real modules to 7.1e−7. The level-1 table matches the real output to 1.7e−7, and masked forwards to 1.3e−7.
- **Track 2:** `R/pixel_width_chain/smoke__v1.json`. The frozen block-3 patch readouts reproduce the saved evaluation shard exactly (0.0). The 53/72 table matches real block-12 patches to 7.4e−7.
- **Track 3:** `R/natural_width_error/smoke__v1.json`. The circuit feature's head computation reproduces native type-5 dw codes to 1.2e−6. The correction respects the budget. Replay zero-move parity is bit-exact, and the mover stays within budget and on level-0 person candidates only.

## Blocked or waiting

- Every full run is waiting for Aryan; the commands are in `notes/REPRODUCIBILITY.md`.
- **Level 1 may be underpowered.** The smoke found 3 pairs in 2 images. If fewer than 50 confirmation images contribute, a larger registered cohort is needed.
- **Second detector.** FCOS is feasible only with frozen GroupNorm at the last bbox-tower layer, and it is gated on the expansion rule. No other detector's weights are cached; using one would need a download.
- **Track 3 correction and confirmation.** Gated on the development gain. A confirmation needs a newly registered unused cohort, which is Aryan's decision.
