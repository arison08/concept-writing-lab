# Visual-hypothesis runner

`research/visual_test.py` tests explicit pixel computations against the trained SSDLite. It measures how controlled image edits move input 53 and input 72, then traces how the same edits travel through channel 229's route and both heads. The first protocol is `research/visual_protocols/input53_pixel_hypotheses.toml`.

## Steps

| Step | Command | Reads | Writes |
|---|---|---|---|
| validate | `visual_test.py validate P` | protocol, feature self-test | nothing |
| replay | `visual_test.py replay P --tag T` | saved gratings, natural signed edits, context-sweep smoke | `visual_runs/<id>__replay__T/` |
| measure | `visual_test.py measure P --split S --tag T [--images N] [--hours H]` | the split's images | `visual_runs/<id>__S__T/` (resumable) |
| heads | `visual_test.py heads RUN_DIR` | raw rows | `heads.md`, `heads.json` in the run |
| fit | `visual_test.py fit P --run DISCOVERY_RUN --tag T` | discovery rows only | `visual_runs/<id>__frozen__T.json` |
| evaluate | `visual_test.py evaluate P --frozen F --run HELD_OUT_RUN --tag T` | the frozen model, held-out rows | `visual_runs/<id>__evaluation__T/` |
| smoke | `visual_test.py smoke P --tag T` | all of the above, small | the same, tagged `T_smoke` |

**Pilot coverage.** Run discovery measurement, fit and freeze, validation measurement, then evaluation. Fit and evaluation require every declared shard, with protocol, source split, and code matching the measurement manifest. The explicit smoke chain uses its own smaller split manifests. Ridge column scales are learned within each discovery training fold and refitted on all discovery rows for the frozen model.

**Resuming a measurement.** Rerun the same command and completed images are skipped. Each image's shard is written atomically after the image finishes, so an interrupted image leaves no partial result. `--images N` limits one call to the first N images of the recorded split; a later call with a larger N continues from there. If the protocol, code, split, or anchors change, the run refuses to resume and asks for a fresh tag. A lock file prevents two processes from writing the same run directory.

## Identities and raw rows

- **Unit:** `"<image_id>:r<row>c<col>"`. Image 0 is the gray canvas used by `grating_full`.
- **Condition:** `family|key=value|...`, with keys sorted.
- **Row ID:** a hash of (image, cell, family, condition, route).
- **Readouts:** each row stores its values as a list `r` in the order given by `manifest.json → readout_keys`, rounded to the shortest decimal that reproduces the float32 value. `store.read_rows` restores them to a dictionary.
- **Roles:**
  - `photo`: the unedited image
  - `control`: the matched baseline for a family at a cell; it fixes the top foreground class for each anchor
  - `edit`: the full pixel edit (route `full`)
  - `patch`: route `p53`, `p72`, `p53_72`, `comp`, or `window`, which copies the edited 3 × 3 window of those projection inputs into the control

**Readouts per row:**
- inputs 53 and 72: 3 × 3 mean and centre
- channel 229 before and after ReLU6
- its route into the four raw type-5 offsets
- for every requested anchor: the four raw offsets, person − background, and baseline top foreground − background

**Anchors** are given as (level, type) and use the actual per-level grid shapes. A level-0 cell maps to the level-l cell that contains its pixel centre. `features` holds A (4), B (energies), C (normalized energies), L (signed cosine and sine responses) and the surround variance. `pixel` holds the per-arm accounting: actual RMS over the aperture and the square, in-band power and its fraction, clipped fraction and excursion, aperture and position, plus family-specific checks.

**Opt-in capture:** `measure.capture = ["full_logits", "channel_vectors"]` saves the level-0 6 × 91 logits, the 112 projection inputs and the 672 feat0 values at the cell to `shards/image_<id>.npz`, keyed by row ID.

## Protocol fields

- **`[protocol]`:** `id`, `version`, `seed` (the base for per-unit seeds), `question`, `status`.
- **`[split.<name>]`:** `ids_from = "far_background_cues_pilot"` and `group = discovery_images | validation_images`, plus an `exposure` note. Fitting reads only `discovery`. IDs come from that saved file, so the val2017 shuffle is never computed and `[4000:5000]` stays sealed.
- **`[units]`:** `cells` (rows and columns 5–14, so the radius-80 feature patch fits inside the image) and `smoke_cells`.
- **`[measure]`:** `threads`, `batch`, `upstream_channels`, `photos`, `capture`, `anchors` (a list of `{levels, types}`, each a list or `"all"`), and `[measure.patch_routes]` (route → channel list, `"all"`, or `"complement:53,72"`).
- **`[[family]]`:** a registered `name`, the family's parameters, `patch_routes` and optional `patch_where` (patches only where the parameters match), `cells` (an optional override), and a `smoke` subtable that overrides parameters in smoke runs.
  - `grating_full`: `angles`, `periods`, `contrasts`, `phases` (eighths of a cycle). Gray canvas; reproduces `upstream_visual_tuning`.
  - `natural_signed_texture`: `arms`, `signs` (remove or add), `doses`. Shares the headroom-scaled baseline; addition is the exact opposite of removal, checked per arm.
  - `aperture_grating`: `angles` (the stripe normal; 90 is horizontal), `periods`, `contrasts`, `phases` (quarters of a cycle), `radius`, `fill`. Reproduces `orientation_context_sweep`.
  - `phase_shuffle`: `arms`, `signs`, `dose`, `match` (`band_power` or `rms`). Phases are seeded per unit. The final in-band power and RMS of both arms are measured after tapering, and residual mismatches are reported.
  - `surround`: `center = {angle, period, contrast}`, `radius_center`, `radius_in`, `radius_out`, `edge`, `fill`, `surround_angles`, `surround_contrasts`. Arms: centre only, surround only, and centre + surround at each surround setting.
- **`[features]`:** set A is fixed: the radius-80 tapered patch and 24–48 px band of `natural_orientation_cue`.
  - `[features.oriented]`: `orientations`, `periods`, `sigma_cycles` (envelope σ as a fraction of the period), and `pool_sigma` (Gaussian pooling at the cell centre).
  - `[features.normalization]`: `surround_in`, `surround_out` (at most 80), and `c50`.
- **`[evaluate]`:** `targets`, `lambdas`, `fit_phases`, `folds`, `fold_seed`, `bootstrap_reps`, `bootstrap_seed`.
- **`[replay]`:** `tolerance`, `grating_rows`, `natural_image`, `context_sweep_dir`.
- **`[smoke]`:** `images_discovery`, `images_validation`, `bootstrap_reps`.

## Adding an experiment

- **New edit family:** write a class in `families.py` with `conditions()`, `control_image()` and `render()` that returns the unclamped image and its `pixel_stats`, then register it in `FAMILIES`.
- **New readout site:** extend `Detector.readouts` and `store.readout_keys` together.
- **New feature set:** add it to `features.py`, then to `evaluate.SETS` and `feature_vector`.

Bump the protocol `version` and use a fresh tag.
