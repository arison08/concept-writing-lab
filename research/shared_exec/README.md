# Shared multi-experiment execution layer (prototype)

`research/shared_exec_test.py` runs several experiment specs over the same images in one pass. The layer gives every detector forward a stable ID and executes each unique forward once. Each forward stores the union of its requested readouts and taps, and each experiment scores its own contrasts offline from the stored raw values.

The first spec is `research/shared_exec_specs/surround_first_study.toml`. It combines three experiments, all on the visual pilot's surround stimuli:

- the visual pilot's surround arms: full edits and projection-input patch routes
- the SE-gain clamp and transplant design
- a multi-stage trace of input 53's centre-by-surround response

## Steps

| Step | Command | Reads | Writes |
|---|---|---|---|
| validate | `shared_exec_test.py validate SPEC` | spec, pinned stimulus protocol | nothing |
| plan | `shared_exec_test.py plan SPEC [--cells bench\|full] [--images N]` | spec, checkpoint hash, model transform | nothing (dry run: requested and unique forwards) |
| run | `shared_exec_test.py run SPEC --tag T [--cells bench\|full] [--images N] [--hours H]` | the split's images | `audit/shared_exec_runs/<plan>__discovery__<T>/` (resumable) |
| score | `shared_exec_test.py score SPEC --run DIR` | stored shards only; requires exact coverage | `DIR/three_questions.md` |
| independent | `shared_exec_test.py independent SPEC --out DIR` | images; the existing visual and SE-gain runners, unchanged | per-runner records and `metrics.json` |
| bench | `shared_exec_test.py bench SPEC --tag T` | everything above on two bench images | `audit/shared_exec_runs/<plan>__bench__<T>/` |

## Forward identity

A forward ID is the SHA-256 of canonical JSON with four parts:

- **checkpoint:** the weights name and the checkpoint file's SHA-256
- **preprocessing:** the photo loader and the `model.transform` parameters
- **stimulus:** the renderer class and its code hash, the stimulus-config hash, seed, image ID, cell and condition
- **ops:** the complete intervention, in order

Op kinds:

- `gain_replace` names the SE `scale_activation` site and the **donor forward's ID**.
- `x_patch` names the projection-input site, the channels, the window, and the donor forward's ID.

The ID does not depend on which experiment asked for the forward or in what order. Execution records each rendered tensor's SHA-256, and runs are compared on those hashes.

How forwards are classified and kept apart:

- **Kinds:** `intact`, `gain_identity` (every gain replaced by the same stimulus's own intact gains; a check arm), `gain_replace` (clamp or transplant), and `x_patch` (a partial forward from patched projection inputs).
- **Merged:** a clamp and a transplant with the same image, sites and donor are one computation, so they share a forward.
- **Kept separate:** identical pixels with different gain sources, different block sets, or a gain transplant versus an activation patch.

## Execution and audit

For each cell, the executor runs:

1. intact full forwards (their gains and projection inputs become donors)
2. gain-replacing forwards, one dependency level per batch
3. patch forwards, from cached projection inputs through the heads

After every batch it asserts that no forward hook or pre-hook remains in the model. Hooks are also removed when an exception is raised.

Per image, the run records:

- the identity-versus-intact full-output difference
- applied gains versus donor gains
- a hooked capture versus an unhooked rerun of the same batch
- a sentinel forward before and after the image
- per-block gain provenance: source forward, fingerprint, deviation from donor, and shift from the image's own gains

## Readouts and taps

Readouts use the visual runner's formulas exactly: `x<ch>`, `x<ch>_center`, `g229_pre`, `g229_post`, `route229_<offset>`, `L<l>t<a>:<offset>` and `L<l>t<a>:person_margin`. An experiment lists them in `readouts`, or expands them with `anchors = [{levels, types}]`.

Taps (`[[tap]]`) keep selected channels in a window around the cell; they never store whole maps.

| site | taps |
|---|---|
| `backbone:<i>` | output of `features[0][i]`; full forwards only when i ≤ 12 |
| `proj_inputs` | the 112 projection inputs |
| `feat0` | the 672 feat0 channels |
| `se_gain` | the five applied gain vectors |

Each tap sets `channels` (a list or `"all"`), `size` (window side) and `reduce` (`mean` or `values`). Experiments request taps with `taps` (every arm) or `natural_taps` (intact arms only).

## Store and resume

Each image is written atomically as a `json.gz` shard plus an `npz` file of vector taps. The shard header carries:

- the manifest hash
- the schema hash: readouts, taps, routes and SE sets per experiment
- that image's plan hash

Rerunning `run` with the same tag resumes, as long as the manifest matches. It covers spec, schema, code, checkpoint, preprocessing, stimulus, split and per-image plan hashes. A mismatch is refused. Scoring requires exactly the manifest's images.

`invocations.jsonl` logs each invocation's:

- wall and measuring time
- full and partial forwards
- peak RSS
- storage

## Splits

Image IDs come only from the saved 46/46 boundary split (`far_background_cues_pilot.json`) through `visual_runner.store.split_ids`, using the discovery group. The val2017 shuffle is never formed, so `[4000:5000]` and `[3000:3200]` stay sealed.

## Adding an experiment

1. Add an `[[experiment]]` with a new `kind` to the spec.
2. Add its request generator in `plan.Planner.requests`, returning labelled (stimulus, ops) arms.
3. Add its offline scorer in `analysis.py`.

New stimulus families need a stimulus identity and a renderer in `plan.Planner.stimulus` and `execute.Executor._render`.

## Commands for the later pilot (fish)

These are for after the SE-gain v1 measurement finishes. Run one CPU job at a time. The full plan is 102,672 unique forwards over 46 images × 8 cells, versus 112,976 if each experiment ran alone. At the benchmark's rate that is roughly 75–90 minutes at 2 threads. `run` resumes if rerun unchanged.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/shared_exec_test.py plan research/shared_exec_specs/surround_first_study.toml --cells full
nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --why="shared exec pilot" .venv/bin/python research/shared_exec_test.py run research/shared_exec_specs/surround_first_study.toml --tag pilot_v1 --cells full --hours 4 >> research/audit/shared_exec_runs/surround_first_study_pilot_v1.log 2>&1 &
.venv/bin/python research/shared_exec_test.py score research/shared_exec_specs/surround_first_study.toml --run research/audit/shared_exec_runs/surround_first_study__discovery__pilot_v1
```

The discovery images were already measured by the visual pilot (surround arms) and are being measured by SE-gain v1 (gain arms). A shared pilot on them adds the multi-stage taps and puts all readouts in one store, but it is not new evidence for the SE question. Point a later spec at a new split source for that.
