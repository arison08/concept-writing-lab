# Shared execution layer: smoke, parity and benchmark

Spec `research/shared_exec_specs/surround_first_study.toml` (sha256 0a6ec6bbc8d4). Two previously used discovery images, bench cells, all six surround settings, three experiments (visual surround arms, SE-gain design, stage trace). Both reserved slices stay sealed: [4000:5000] and [3000:3200] sealed: image ids come only from the saved 46/46 boundary split (far_background_cues_pilot.json); the val2017 shuffle is never formed and no shortlist_fresh record is read.

## Plan (dry run)

- Requested forwards: 1468 (visual_surround 316, se_gain_surround 1056, stage_trace 96).
- After deduplication within each experiment (what independent runners need): 1228 (visual_surround 316, se_gain_surround 856, stage_trace 56).
- Unique forwards across experiments: 1116 (856 full, 260 partial); by kind {'intact': 56, 'x_patch': 260, 'gain_identity': 56, 'gain_replace': 744}; 56 forwards are requested by more than one experiment.
- Stable ids: reversing the experiment order gives the same ids, unions and plan hashes: pass; plan hashes recomputed in this process equal the subprocess run's: pass; shared r1 and r2 have the same ids: pass.

## Actual work, time, memory, storage

| run | detector forwards (full + partial) | measuring time (s) | process wall (s) | peak RSS (MB) | stored (MB) |
|---|---:|---:|---:|---:|---:|
| independent_r1 | 1324 (1064 + 260) | 49.6 | 53.0 | 1495 | 0.75 |
| shared_r1 | 1148 (888 + 260) | 38.2 | 42.0 | 1231 | 0.83 |
| shared_r2 | 1148 (888 + 260) | 41.6 | 45.2 | 1233 | 0.83 |
| independent_r2 | 1324 (1064 + 260) | 55.8 | 60.1 | 1476 | 0.75 |

Independent components (r1): visual: 56 + 260 forwards, 5.5s; se_gain: 920 + 0 forwards, 40.2s; stage_trace: 88 + 0 forwards, 3.9s. Independent storage is these records serialized the way each runner stores them. The visual runner's pixel-feature computation took 0.3s of its time; the shared layer stores raw measurements and leaves pixel features to offline scoring.

- **Forward savings:** 1324 → 1148 executed forwards (13.3% fewer), counting every runner's own audit forwards on both sides.
- **Measuring time:** 52.7s → 39.9s mean of two ABBA repetitions (1.32× speedup); excluding the visual pixel features from the independent side: 52.4s (1.31×).
- The SE-gain v1 measurement was running on 2 of 12 cores during the benchmark; both sides ran under the same load in ABBA order.

## Parity: shared r1 versus independent r1

- Visual runner rows: 316 rows, 20540 overlapping values, max abs 6.27e-06, unmatched 0.
- SE-gain runner arms: 856 arms, 12840 values, max abs 0.00e+00, unmatched 0. Natural gain vectors: 280, max abs 0.00e+00. Gain source per block: 4000 compared, 0 mismatches; replaced-block fingerprints bit-identical 1520/1520. SE runner's own checks: pass.
- Stage trace alone versus shared: 56 forwards, readouts max abs 0.00e+00, taps max abs 0.00e+00.
- Verdict at tolerance 0.0001: pass (r2 pair: pass). Differences come from float32 accumulation order under different batch composition.
- Shared r1 versus shared r2 (same plan, same batches): readouts max abs 0.0e+00, taps 0.0e+00, stimulus hashes equal pass.

## Arms that must stay separate (image 2431, cell [8, 8], primary setting)

| case | kinds | distinct ids | same pixels | gain sources differ | max abs readout difference | x53 a / b | result |
|---|---|---|---|---|---:|---|---|
| identical CS pixels, gains from C vs gains from ctrl (all five blocks) | gain_replace / gain_replace | True | True | True | 5.417e-02 | -0.1388 / -0.1023 | pass |
| identical S pixels, block 11 gains from ctrl vs all five from ctrl | gain_replace / gain_replace | True | True | True | 8.523e-01 | -0.1387 / -0.1219 | pass |
| intact CS vs identity gain replacement on CS | intact / gain_identity | True | True | True | 0.000e+00 | -0.1129 / -0.1129 | pass |
| control pixels: S gains transplanted (all5) vs S's 112-input window patched | gain_replace / x_patch | True | True | True | 3.443e+00 | -0.2760 / -0.1316 | pass |

Merged as intended: the intact centre+surround forward requested by the visual, SE and stage experiments is one forward (`fb03f5ecfe8fcd752c559`): pass.

## Hooks and intervention audit (shared r1)

- Hooks remaining after any batch: 0; at the end of each image: 0.
- Exception raised inside a hooked forward: hooks left 0 (pass).
- Identity gain replacement versus intact (full outputs): 0.0e+00. Applied versus donor gains: 0.0e+00. Hooked capture versus unhooked rerun of the same batch: 0.0e+00. Sentinel before/after each image: 0.0e+00.

## Resume after interruption

- Hard exit (`os._exit(9)`) during the second image after three batches: exit code 9; first shard present True, second absent True, no partial files True (['image_2431.json.gz', 'image_2431.npz']).
- Scoring the interrupted run was refused for incomplete coverage: True.
- Resuming the same directory with a changed schema (one extra readout) was refused: True (exit 1).
- Resuming with the original spec executed only image [3255] (444 full forwards including that image's audit forwards, plus 130 partial; 558 unique forwards planned for it).
- Resumed run versus uninterrupted r1: same ids True, readouts max abs 0.0e+00, taps 0.0e+00.
- Resume: pass.

## Science report

[Three questions from the same arms](shared_r1/three_questions.md), `research/audit/shared_exec_runs/surround_first_study__bench__bench_v2/shared_r1/three_questions.md`.

