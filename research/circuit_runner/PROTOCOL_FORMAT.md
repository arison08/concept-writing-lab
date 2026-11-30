# Circuit test protocols

A protocol is a TOML file in `research/circuit_protocols/` that says what you think the detector computes and how to test it. The runner, `research/circuit_test.py`, executes the whole cycle from it:

1. verify inputs and the split
2. replay the interventions
3. trace the signal through named stages
4. compare predictions with measured effects
5. write a report another session can pick up

The examples are `channel229_hinge.toml` (a reproduction of a frozen test), `toy_signed_paths.toml` (hand-checkable), and `person_margin_swap.example.toml` (a classification trace).

## Steps

| Step | Command | Reads | Writes |
|---|---|---|---|
| validate | `circuit_test.py validate P` | the protocol only | nothing |
| smoke | `circuit_test.py smoke P --split S --tag T [--limit N]` | toy head; the first N images of the split | `circuit_runs/<id>__<S>__smoke__<T>/` |
| freeze | `circuit_test.py freeze P --split S --tag T --smoke-dir D` | saved split artifacts (no images, no model) | `circuit_runs/<id>__<S>__manifest__<T>.json` |
| run | `circuit_test.py run --manifest M --tag T` | the whole split | `circuit_runs/<id>__<S>__run__<T>/` |
| chain | `circuit_test.py chain P --split S --tag T` | validate, smoke, freeze, run | all of the above |

- **Chain** refuses splits marked `reserved = true`. Reserved evaluation needs an explicit `freeze` and then `run --manifest`.
- **Smoke** always runs the built-in toy self-test first. It checks the sign reversal, exact accounting, the in-place ReLU6 hook, and an exact hinge interaction. For SSDLite it also checks:
  - the local fixed-cell evaluation against a full 20 × 20 forward
  - agreement with the frozen `channel229_hinge_fresh.measure_image` on the first image
  - every replayed field against the saved records
- **Freeze** refuses unless the smoke passed with the same protocol and code hashes.
- **Run** stops before measuring anything if the protocol hash, any code hash, any source-artifact hash, or the split IDs differ from the manifest. Run is the only step that reports a verdict on the full split.
- **Tags:** an existing tag is never overwritten. Earlier results are read only, as references.

## Outputs of a smoke or run

- **`result.json`:** hashes (protocol, 13 code files, source artifacts), split provenance, seeds, unit and image counts, every check maximum, the saved-record comparison, the decision, the stage summary, the worked pair, counterexamples, the readout summary, and the reproduction of a saved reference.
- **`records.jsonl.gz`:** one line per unit (pair × direction). For each intervention config it has:
  - stage values of the traced channel
  - the gate change
  - for every readout: the measured change, the exact contribution sum, the traced channel's contribution, the channel-set sums, and the accounting error
- **`report.md`:**
  - the claim levels: exact accounting, intervention prediction, and final detections, the last of which is never claimed
  - provenance
  - a stage-by-stage path diagram with per-stage interaction
  - one worked pair and the largest counterexamples
  - the decision tables, all readouts, every check, and the reproduction

## Fields

### `[protocol]`
| Field | Meaning |
|---|---|
| `id` | short name used in output paths |
| `version` | integer; bump it whenever the protocol changes, and freeze again |
| `model` | `ssdlite_first_level_heads` (level-0 regression and classification heads at one fixed cell) or `toy_two_channel_head` |
| `question` | the claim in one or two sentences |
| `status` | optional free text, for example "reproduction" or "exploratory" |

### `[split.<name>]`
| Field | Meaning |
|---|---|
| `source` | `toy_cases`, `upstream_swap_pilot` (46 discovery images, 1,762 pairs), `shortlist_fresh_v1_pairs` (`[3000:3200]`, 7,669 pairs), or `natural_phase_control_v1` (184 previously used texture windows in 38 boundary-pilot images, in saved row order) |
| `reserved` | `true` forces explicit freeze and run; required for `shortlist_fresh_v1_pairs` |
| `reference` | optional saved result to reproduce, read only |
| `image_group`, `group_seed` | `natural_phase_control_v1` only: split the images into `rank` (first ⌊n/2⌋ of the sorted IDs permuted by `default_rng(group_seed)`) and `test` (the rest). Units of the other group are not measured, but the edit generator still advances through them, so the edits stay identical to the saved ones. |

Sources take image IDs only from saved, hashed artifacts. No source computes the val2017 shuffle, so `[4000:5000]` IDs are never formed. A new split means a new source class in `sources.py`, with its own provenance and saved-record comparison.

### `[units]` (descriptive)
`kind`, `directions`, `donor`, and `recipient` describe what one replayed unit is. For SSDLite, a unit is one matched pair in one direction. In `into_inactive` the donor is the active cell and the recipient the inactive one.

### `[intervention]`
| Field | Meaning |
|---|---|
| `kind` | `window_swap` (SSDLite: the donor's 3 × 3 window of the listed projection inputs replaces the recipient's), `image_edit_patch` (SSDLite: edit the pixels, then copy the edited 3 × 3 window of chosen projection inputs into the unedited image), or `window_add` (toy: add values to the 3 × 3 input window) |
| `site`, `window` | descriptive text kept in the report |
| `[intervention.configs]` | name → channel list (full swap), name → `{channels = [...], strength = α}` (fractional swap: the listed inputs become (1 − α)·recipient + α·donor; α = 1 is identical to the full swap), name → {channel: value} (toy add), or `"identity"`. An identity control is required, and every output must be unchanged under it. |

#### `image_edit_patch`
| Field | Meaning |
|---|---|
| `edit` | edit family; currently `matched_phase_edit`, which regenerates `natural_orientation_phase_control.py` edits exactly (same luminance patch, headroom scaling, and seeded generator consumed once per unit in saved order; requires the `natural_phase_control_v1` source) |
| `[intervention.arms]` | name → `{edit_arm, sign}`; `edit_arm` is one of aligned/shuffled horizontal/vertical, `sign` ±1. Each arm gives one edited image per unit. |
| `[intervention.patch_sets]` | name → channel list, `"all"` (all 112 inputs, equal to the full edit at the cell because the level-0 heads read only that window), or `"complement:<set>"` |

The runner expands arms × patch sets into configs named `<arm>|<set>`, plus `identity`.

#### `[intervention.generate]`
| Field | Meaning |
|---|---|
| `each_input = true` | adds patch sets `in0` … `in111`, one projection input each |
| `nested_from_ranking = {run, sizes, controls, control_seed}` | reads the frozen order from `<run>/result.json` (a `rank_inputs` run) and adds `top<k>` (the first k inputs) and `ctrl<k>_<dd>` (`controls` random size-k sets drawn by `default_rng(control_seed)` from inputs outside the largest ranked set). The ranking file becomes a dependency: `freeze` records its SHA-256 and `run` refuses if it changed. Validation fails until the ranking run exists. Optional: `complements = true` adds `comp<k>` (the other 112 − k inputs); `control_pool = "all"` draws controls from all 112 inputs, which is needed when the largest set leaves too few inputs outside it. |

#### `[contrast]`
name → {arm: coefficient}. A linear combination of arms applied to every measured quantity: readouts, contributions, and stage values. Exact accounting is therefore preserved.

### `[trace]`
| Field | Meaning |
|---|---|
| `channel` | the channel followed through the stages (for SSDLite, a feat0 channel and its head channel) |
| `head` | `reg` or `cls`: whose depthwise, BatchNorm and ReLU6 channel is traced. The primary readout must be on the same head. |
| `upstream_channels` | projection inputs whose window change is reported as the first stage |
| `stages` | SSDLite: `upstream_window → projection_pre_hardswish → hardswish → gate_pre_relu6 → post_relu6 → contribution → head_output`. Toy: `upstream_window → gate_pre_relu6 → post_relu6 → contribution → head_output`. |

The recipient cell and the anchor stay fixed for every config.

### `[[readout]]` (any number, all served by one replay)
| Kind | Fields | Readout vector over the 672 post-ReLU6 channels |
|---|---|---|
| `regression_offset` | `anchor_type` (0–5), `offset` (dx, dy, dw, dh) | regression `W_out[type*4 + j]` |
| `regression_offsets_all` | none | 24 readouts named `<name>:t<type>:<offset>` |
| `classification_margin` | `anchor_type`, `positive`, `negative` (class indices; 1 = person, 0 = background) | `W_cls[type*91 + pos] − W_cls[type*91 + neg]` |
| `classification_logit` | `anchor_type`, `class` | `W_cls[type*91 + class]` |
| `toy_output` | none | toy readout row |

`role` is `primary` (exactly one), `secondary`, or `descriptive`.

For every readout and config, the runner records:
- the measured change of the real head output
- the exact accounting sum Σ_c Δpost_c · w_c, where the bias cancels
- the traced channel's term
- the channel-set sums

### `[channel_sets]`
name → channel list. The sums are recorded for every readout, and `channel_set_sum` predictions use them.

### `[[prediction]]`
| `rule` | Fields | Value |
|---|---|---|
| `gate_sum_then_relu6` | `singles = [A, B]`, `readout` | w · (ReLU6(g0 + Δg_A + Δg_B) − ReLU6(g0)), where w is the traced channel's readout weight |
| `sum_of_single_contributions` | `singles`, `readout` | traced contribution under A + traced contribution under B |
| `channel_set_sum` | `channel_set`, `config`, `readout` | the set's contribution sum under that config |
| `zero` | none | 0 |
| `linear_gate_interpolation` | none (used by `gate_interpolation`) | g(α) = g(0) + α·(g(1) − g(0)) for the traced pre-ReLU6 gate |

`[comparison] joint = "<config>"` names the joint config for the stage diagram when the decision isn't the hinge adapter.

### `[selection]`
`rule` and `uses`. `uses` may list `baseline` and `singles`. A `gate_interpolation` protocol may also list `endpoints` (the α = 0 and α = 1 measurements). Validation rejects any selection that reads the outcome being scored.

### `[decision]`
- **`channel229_hinge_v1`:** calls `channel229_hinge_fresh.score_all` and `selection_checks` unchanged. These provide image-weighted MAEs, a paired image bootstrap, D, Q against the 0.15 bar, gate tolerance, the sign rule, and the total-width split.
  - `primary`, `readout_keys` (dw and dh to readout names)
  - `informative_threshold`, `q_bar`, `gate_tolerance_abs`, `gate_tolerance_rel`, `zero_rule`, `bootstrap_reps`, `bootstrap_seed` must equal the frozen constants, or validation fails.
- **`paired_image_mae`:** a generic two-prediction comparison.
  - `target = {quantity = "head_output" | "traced_contribution", config, readout}`, `prediction`, `baseline`, `conditions` (directions), optional `selection = "informative"`, `q_bar`, `bootstrap_reps`, `bootstrap_seed`.
  - D = MAE(prediction) − MAE(baseline), image-weighted, with a percentile image bootstrap.
- **`gate_interpolation`:** predicts the traced gate at intermediate strengths from the endpoints of each `[[decision.series]]`, where each series has `name` and `configs` (fractional configs of one channel set, strengths rising from 0 to 1).
  - fields: `directions`, `primary = {series, direction}`, `open_threshold` (open = gate above it), `state_bar`, optional `route_readout`, `bootstrap_reps`, `bootstrap_seed`
  - reports, per series and direction: the image-weighted gate MAE and signed error, the largest error, the signed error by strength, and state changes (the predicted open/closed state is wrong) over all intermediate points and over points of straddling units, where g(0) and g(1) lie on opposite sides of the threshold
  - the verdict uses the changed-state fraction among straddling points: supported if its upper 95% bound is at most `state_bar`, refuted if its lower bound is above it, otherwise inconclusive
  - secondary: the route predicted as w·(ReLU6(g pred) − ReLU6(g(0))) against the linear-in-strength route α·route(1)
  - the report replaces the joint-versus-singles diagram with stage values at each strength and each stage's bend away from a straight line in α
- **`hardswish_interpolation`:** the same series and fractional configs as `gate_interpolation`, with a rule built from the known operations: g(α) = s·Σ_k w_k·mask_k·Hardswish(z_k(0) + α(z_k(1) − z_k(0))) + b, where z_k is the traced channel's projection value at the nine window positions. Nothing is fitted.
  - **inputs:** the rule reads only the endpoint projection windows, the border mask, and the frozen kernel and folded BatchNorm, through a predictor view. A leakage check recomputes predictions with every intermediate replay field set to NaN.
  - **scoring:** against the gates saved by `reference_run` (required), so no intermediate activation from the new replay is used. The replay's own intermediate gates are only an agreement check.
  - **fields:** `directions`, `primary`, `open_threshold`, `mae_bar`, `reference_run`, optional `route_readout`, `bootstrap_reps`, `bootstrap_seed`.
  - **reports:**
    - wrong states fixed and introduced against the straight line
    - predicted correction (rule − line) against measured line error: correlation, slope, signed residual, the ten largest errors, border against interior, and an unmasked-border check
    - which misses had a window position whose projection segment crossed a Hardswish breakpoint (−3 or +3)
    - a nine-position worked point
  - **verdict:** "accounts for" if the rule's gate-MAE upper bound is at most `mae_bar` and no state is wrong; "improves but leaves error" if the paired MAE-difference interval is below 0; otherwise "does not improve".
- **`patch_decomposition`:** which patch set carries a contrast.
  - fields: `contrast`, `readouts` (any number, for example width and person margin from the same replay), `sets = {full, selected, complement, control?}`, `majority_share`, `bootstrap_reps`, `bootstrap_seed`
  - validation requires that `selected` and `complement` partition `full`
  - for each readout and patch set: the image-weighted contrast with an interval, the share of the full contrast (ratio of image means, paired bootstrap), and the channel-229 contrast; also the interaction full − selected − complement (signed, absolute, and relative to |full|)
  - verdict per readout:
    - no full-edit contrast → nothing to attribute
    - selected share lower bound ≥ `majority_share` → selected carries most
    - complement share lower bound ≥ `majority_share` → the complement carries most
    - otherwise split or inconclusive
  - the report shows the signal path under each set with a per-stage interaction column, a worked cell, and the largest interactions
- **`rank_inputs`:** ranks single-input patches on one image group and freezes the order.
  - fields: `readout`, `contrast`, `target_set` (the full edit), `bootstrap_reps`, `bootstrap_seed`
  - score: the image-weighted mean |contrast| with only that input patched; ties go to the lower index
  - also reports signed means, sign consistency across images, the additivity of all singles against the full edit, and an in-sample cumulative sum of the top-k singles
  - it tests nothing
- **`nested_set_reproduction`:** scores the frozen `top<k>` sets on the other image group against `ctrl<k>_<dd>`.
  - fields: `readout`, `contrast`, `target_set`, `r2_bar`, `bootstrap_reps`, `bootstrap_seed`
  - target: the per-cell full-edit contrast
  - per set: image-weighted MAE, pooled R², within-image R² (image means removed, so per-cell variation is scored even when the average direction differs across images), and Pearson r, with image-bootstrap intervals for the ranked sets. Per size: the control mean MAE, mean and maximum R², the share of controls at least as good, and the paired MAE difference from the control mean.
  - verdict: the smallest k with R² lower bound ≥ `r2_bar` that also beats the controls
  - requires `rank` and `test` groups to be disjoint
- **`set_size_curve`:** a follow-up that separates a distributed response from interacting groups.
  - fields: `readout`, `contrast`, `target_set`, `gain_from`, `gain_to`, `interaction_large`, `interaction_small`, `bootstrap_reps`, `bootstrap_seed`; needs `complements = true`
  - per size k: the ranked set S's pooled and within-image R² against the full edit F (with intervals), the complement C's R², the R² of S + C, the interaction I = F − S − C (signed, mean |I| / mean |F| with an interval, and its variance share), and same-size random sets (mean and maximum R², share at least as good)
  - **steady gain:** R² non-decreasing from k = 8 on, *and* a paired-bootstrap gain from `gain_from` to `gain_to` with lower bound > 0
  - **interaction:** large if the relative-interaction lower bound ≥ `interaction_large` at some k; small if every upper bound ≤ `interaction_small`
- **`expectations`:** a list of `[[expect]]` entries: `config`, `readout`, `quantity` (`measured`, `traced`, `contribution_sum`, `accounting_error`, `gate_change`, `per_channel:<i>`, or `uncloned_hook_value`), `value`, `tol`, and `note`.

## Adding the next experiment

1. Copy a protocol, change `id`, `question`, the readouts, the predictions and the decision, then run `validate`.
2. Run `smoke` on discovery, read `report.md`, and adjust before freezing.
3. A new readout on the existing heads is one `[[readout]]` entry. A new readout on another level needs an engine.
4. A new intervention kind (for example matched image edits) needs a method in the engine that produces the edited projection-input window, plus a validation entry. The stages, readouts, decisions and report are unchanged.

### Image edits

`texture_edit_paths.toml` traces matched aligned-versus-shuffled vertical texture edits into type-5 width and the person margin. The edit, the full-window equivalence, and the saved effects are checked in every smoke. A new edit family needs a class in `edits.py` that regenerates the edited image for a unit, and an entry in `protocol.EDIT_FAMILIES`. The rest of the runner is unchanged.
