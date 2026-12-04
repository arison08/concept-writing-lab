# Research log

This log is chronological, newest last. Each entry records why the next decision was made. It covers only the milestones that explain the current direction. Earlier history is in [STATUS.md](STATUS.md), [PROGRESS.md](PROGRESS.md), [research_track.md](research_track.md) and the [archived Claude skill](archive/claude-detector-wsp-2026-11-29.md). The live summary is the [dashboard](DASHBOARD.md).

**Dates.** The phase-run artifacts are untracked, so entry dates come from the scored artifact's local modification time. Where git history fixes a date, the entry says so. Fields that the artifacts cannot verify are marked *unspecified*.

**Cohort names used below.**
- *Development (view series)*: 22 images from the trust-region development set (tuning 64–95), with 21 annotation-scored detections in 11 images. Fits and selections use this cohort, so its results are in-sample.
- *Engineering (exposed)*: 103 tuning `[0:500]` images taken from the `phase_hinge_box_target` evaluation pool. Earlier whole-slice runs, the FCOS work, the SSDLite resize study and the SSDLite box/score studies all used these images. From `phase_site_leverage_view_target` on, scoring uses 140 annotation-matched level-0 type-5 detections in 68 of them.

---

### 2026-12-02 · `phase_circuit_search` · `acdc_v2`
- **Question:** Does ACDC-style greedy pruning of channel corrections find a smaller set that restores the early-site phase effect as well as the frozen channel sets do?
- **Cohort and prior exposure:** the 46 reused validation images at 32/16 and 24/48 px spacing. This is a retrospective method comparison on saved targets, and the 24/48 px stimuli had already been started under the original protocol.
- **Result:** At block 1, pruning picked the existing magnitude pair [3, 15], which recovered 96.5% and 95.3% of the gain. The pruned four [3, 6, 7, 15] recovered 99.2%. At the stem, the pruned and solo-ranked fours did not differ conclusively.
- **Decision:** ACDC-style pruning is a usable tool on this codebase. A new ACDC test should target one reproducible detector response on separate images; it is queued as dashboard item 3.
- **Evidence:** [32/16 comparison](../research/audit/phase_runs/phase_circuit_search__acdc_v2/measure_prior/comparison.json) · [24/48 report](../research/audit/phase_runs/phase_circuit_search__acdc_v2/measure_new/report.md) · [commands](REPRODUCIBILITY.md#greedy-circuit-search-against-the-frozen-channel-sets) · git commit `de0387c`

### 2026-12-03 · `phase_hinge_reference_steer` · `evaluation__v1`, `replication__v1`
- **Question:** Does a hinge shift chosen against the same-probe reference reduce width error compared with no shift and with the separate-probe and swapped-reference controls?
- **Cohort and prior exposure:** 25 registered primary pairs and 36 secondary pairs. The photos had been used in other detector work. Registration found no earlier phase or hinge exposure.
- **Result:** Relative width MSE fell 3.04% [1.54, 4.97] on the primary cohort and 0.91% [0.58, 1.29] on the secondary cohort. R1–R3 passed in both. T1 (quarter-step trial) did not pass.
- **Decision:** Steering works when the target is the detector's own width. Next, test whether the same move helps a box judged against annotations.
- **Evidence:** [protocol](../research/phase_protocols/phase_hinge_reference_steer.md) · [primary score](../research/audit/phase_runs/phase_hinge_reference_steer/evaluation__v1/score.json) · [replication score](../research/audit/phase_runs/phase_hinge_reference_steer/replication__v1/score.json)

### 2026-12-03 · `phase_hinge_box_target` · `v1`
- **Question:** Does the reference-aware move, aimed at the COCO annotation, improve a decoded box at a fixed anchor?
- **Cohort and prior exposure:** 236 targets in 76 tuning images drawn from the 112-image exposed evaluation pool.
- **Result:** The direct move gained +0.000204 [0.000136, 0.000301] IoU. The measured best move reached only +0.000207, below the +0.005 practical threshold.
- **Decision:** The forecast is accurate but the allowed moves barely help. Following the [reading queue for that failure](../research/papers/READING_QUEUES.md#the-forecast-is-accurate-and-the-allowed-moves-barely-help), compare equal-budget edits at different sites.
- **Evidence:** [protocol](../research/phase_protocols/phase_hinge_box_target.md) · [score](../research/audit/phase_runs/phase_hinge_box_target/evaluation__v1/score.json) · [trace](../research/audit/phase_runs/phase_hinge_box_target/trace__v1/summary.json)

### 2026-12-04 · `phase_site_leverage` and `phase_site_leverage_controls` · `v1`
- **Question:** At a matched budget, which tap gives the most box leverage? Does the late advantage survive the ReLU6 range and matched spatial support?
- **Cohort and prior exposure:** 507 annotation-guided targets in 103 exposed tuning images (engineering). Development statistics came from the 32 trust-region development images.
- **Result:** Under the common budget, the gains were early +0.0128, middle +0.0355 and late +0.0655. Under the controls, late beat middle by +0.03291 [0.0291, 0.0371].
- **Decision:** The late regression-head site can move boxes, given a target. A target that does not need annotations is the next problem.
- **Evidence:** [protocol](../research/phase_protocols/phase_site_leverage.md) · [score](../research/audit/phase_runs/phase_site_leverage/evaluation__v1/score.json) · [controls protocol](../research/phase_protocols/phase_site_leverage_controls.md) · [controls score](../research/audit/phase_runs/phase_site_leverage_controls/evaluation__v1/score.json)

### 2026-12-04 · `phase_site_leverage_view_target` · `v1`
- **Question:** Can the median of boxes predicted on transformed views of the same photo stand in for the annotation as the late-edit target?
- **Cohort and prior exposure:** Engineering (exposed); 140 scored detections in 68 images.
- **Result:** The direct median gained +0.00229 [−0.00973, +0.01532] and the bounded edit +0.00148 [−0.00598, +0.00892]. The annotation-guided edit gained +0.06892.
- **Decision:** The bottleneck is the target signal, not the edit. Screen view targets directly.
- **Evidence:** [protocol](../research/phase_protocols/phase_site_leverage_view_target.md) · [score](../research/audit/phase_runs/phase_site_leverage_view_target/score__v1/score.json)

### 2026-12-04 · `phase_view_target_signal` · `v1`
- **Question:** Do any cross-view boxes beat the native box, and does a policy chosen on development find them?
- **Cohort and prior exposure:** The policy was selected on development and scored on engineering (exposed).
- **Result:** The frozen scale1.25 policy gave −0.01163 [−0.02982, +0.00633]. Score-weighted fusion gave +0.00837 [−0.00446, +0.02195]. The annotation-selected best view gave +0.06775 [+0.05021, +0.08740]. Confidence concordance was 0.595.
- **Decision:** Better boxes exist, so the problem is choosing between a view box and the native box. This opened the [reading queue for that problem](../research/papers/READING_QUEUES.md#better-boxes-exist-but-the-detector-cannot-reliably-select-them).
- **Evidence:** [protocol](../research/phase_protocols/phase_view_target_signal.md) · [score](../research/audit/phase_runs/phase_view_target_signal/score__v1/score.json)

### 2026-12-04 · `phase_view_selector` · `v1`
- **Question:** Do confidence and agreement between views tell us when to switch from the native box?
- **Cohort and prior exposure:** Thresholds were chosen on development, where no useful rule appeared, so a locked diagnostic was carried forward. It was scored on engineering (exposed).
- **Result:** −0.00039 [−0.00559, +0.00370], with 27 switches.
- **Decision:** Look for a localization signal that is separate from detector outputs. Try image evidence first, as Snakes suggests.
- **Evidence:** [protocol](../research/phase_protocols/phase_view_selector.md) · [freeze](../research/audit/phase_runs/phase_view_selector/frozen__dev_v1.json) · [score](../research/audit/phase_runs/phase_view_selector/score__v1/score.json)

### 2026-12-04 · `phase_view_image_energy` · `v1` (freeze `dev_v2`)
- **Question:** Do edge and inside–outside contrast cues, measured on the original pixels, predict which box is better? Do they add information beyond confidence and agreement?
- **Cohort and prior exposure:** Fitted on development. `dev_v1` was superseded because it froze a rounded margin. Scored on engineering (exposed).
- **Result:** The pixel-only diagnostic gave −0.00579 [−0.02287, +0.01059], with 25 of 45 switches harmful. As a secondary result, concordance rose from 0.595 to 0.639, +0.04436 [+0.00003, +0.08871].
- **Decision:** The pixel-only switching policy did not advance. The small ranking gain called for a test at matched switching coverage, using the rankers exactly as frozen.
- **Evidence:** [protocol](../research/phase_protocols/phase_view_image_energy.md) · [development results](../research/phase_protocols/phase_view_image_energy_development.md) · [freeze](../research/audit/phase_runs/phase_view_image_energy/frozen__dev_v2.json) · [score](../research/audit/phase_runs/phase_view_image_energy/score__v1/score.json)

### 2026-12-04 · `phase_view_rank_budget` · `v1`
- **Question:** When base and base+combined switch the same share of detections, does base+combined's better ranking produce better boxes?
- **Cohort and prior exposure:** Engineering (exposed) is the population of 6,562 L0T5 detections, with 140 scored in 68 images. This was the fourth run on the cohort. The development replay `dev_v1` is in-sample and was not interpreted.
- **Result:** At c = 0.20, full − base was +0.00767 [+0.00075, +0.01516] and full vs native +0.00644 [−0.00347, +0.01839]. Neither ranker advanced at any coverage. Parity reproduced the published concordances exactly.
- **Decision:** Under the predeclared reading, the line does not advance. Move to a dedicated localization-quality signal, starting with IoU-Net. Codex verified the score and supplied the IoU-Net build prompt. First audit an image-disjoint fit cohort within tuning.
- **Evidence:** [protocol](../research/phase_protocols/phase_view_rank_budget.md) · [smoke](../research/audit/phase_runs/phase_view_rank_budget/smoke__v1.json) · [score](../research/audit/phase_runs/phase_view_rank_budget/score__v1/score.json) · [STATUS entry](STATUS.md)

---

## Template for new entries

```markdown
### YYYY-MM-DD · `experiment_name` · `tag`
- **Question:** the one question the run answers.
- **Cohort and prior exposure:** images/detections, slice, and every earlier study that used them; development, exploratory engineering or confirmation.
- **Result:** decisive comparison with interval; what failed or was inconclusive.
- **Decision:** what we do next and which predeclared rule or reading drove it.
- **Evidence:** protocol · freeze · smoke · score (relative links)
```

## Handoff checklist

**After a smoke test passes (Claude):**
- [ ] Set the experiment's dashboard row to *Smoke passed* and link `smoke__*.json`.
- [ ] Add the exact launch commands to the experiment's REPRODUCIBILITY section, marked pending.
- [ ] STATUS gets a build note only, marked "smoke only, not interpreted". Results do not go in STATUS at this stage.

**After a freeze (Claude or Aryan, before any scoring):**
- [ ] Set the dashboard stage to *Frozen* and link the `frozen__*.json` file, or the protocol section that fixes the rules.
- [ ] Add a log entry naming what was frozen and any superseded freeze.
- [ ] Leave the runner and protocol unchanged from here on. Later changes need a new tag or a new study.

**After a scored run (Aryan launches, Codex analyzes):**
- [ ] Add a STATUS entry with the cohort, prior exposure, decisive comparison, interval, evidence class and links.
- [ ] Update dashboard parts 1–3: the stage, the latest result row, and the next-item order.
- [ ] Add a log entry with the decision and the predeclared reading it followed.
- [ ] In REPRODUCIBILITY, change "pending" to "completed" and link the score.
- [ ] If a paper moves between queued, active and applied, update its status in the dashboard and in READING_QUEUES.
