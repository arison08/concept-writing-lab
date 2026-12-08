# phase_229_cue_rounds: bounded iterative cue study for channel 229 (input-72 route, fixed type-5 readout)

Runner: `research/phase_229_cue_rounds.py`. Specs: `research/phase_protocols/phase_229_cue_rounds/round<k>.json`. Outputs: `research/audit/phase_runs/phase_229_cue_rounds/`.

**Label: development.** Rounds 1–3 use cells from the intact-person `run__v1` registration (200 previously exposed images). Every hypothesis formed after seeing that result is treated as development. An image-disjoint `test` uses later eligible images from the same authorized pool (tuning [0:500], [2500:2900], [3000:4000], minus all earlier exclusions). Confirmation on an unused cohort needs separate approval.

**Precedent.** Lad et al. 2026 (arXiv:2605.12485) describe matched activating and quiet exemplars, nominate a hypothesis, and test it with rendered stimuli in a single open-loop pass. This study adds the requested iteration: each round names two competing explanations and one stimulus that separates them, chosen from what the last round left unresolved.

**Fixed per round (written in the spec before any edited forward; copied with its hash into the run).**
- **Stimulus.** Edits act on a ring around each cell: the centre r ≤ 40 px is protected, the ring ramps in to 48 px and runs to 112–120 px. The ring weight is multiplied by the intact-person weight, which protects every person plus a 16 px buffer.
- **Arms and matching.** Each arm removes a named Gaussian band G_lo − G_hi, optionally one stripe orientation or a sub-ring. A coarse control is also available. All arms at a cell are energy-matched to the smallest.
- **Rendered checks.** Ring perturbation power by period (<8, 8–16, 16–32, >32 px), vertical-stripe share and ring RMS.
- **Spec contents.** The cells rule, the arms, the statistic, the predicted sign, the useful effect size and the restored arms.

**Decision per round.**
- `supported`: the predicted sign at ≥ the useful size, with the 95% whole-image interval excluding 0.
- `opposite`: the interval lies on the other side of 0.
- `unresolved`: anything else.

**Reported for every round.**
- input 72, the eight-input set, the balance, g, ReLU6 transitions, w229 and full-head Y, as separate outcomes;
- each arm minus the control;
- for restored arms: signed Δg, U, F, and the w229 and Y returned by restoring input 72.

**Checks (invalid on failure).**
- protected pixels (centre and persons) bit-identical;
- energy spread ≤ 0.1%;
- identity replay ≤ 1e−12;
- explicit vs real ≤ 1e−4, including restorations;
- recombination ≤ 1e−9;
- native forward equals the registration within 1e−9.

**Stop rule.** Stop when a measurable cue predicts the signed response of a named route on the image-disjoint test, beats its matched control and survives restoration (F's lower bound ≥ 0.5). Also stop after three rounds, or when the remaining tests cannot separate the explanations. In that case, report the strongest partial account and its unexplained counterexample.
