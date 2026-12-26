# Research dashboard

This page records the earlier detector research plan. See the [Discovery Engine report](../showcase/discovery-engine/README.md) for the later synthetic study.

Checked against the saved artifacts on 2026-12-04. The page has four parts: what we are working on, what we learned, what comes next, and which papers feed it. Full results are in [STATUS.md](STATUS.md). The reasons behind each decision are in the [research log](RESEARCH_LOG.md). Data rules are in [REPRODUCIBILITY.md](REPRODUCIBILITY.md#reserved-coco-slices).

**Focus.** From 2026-12-08, [FOCUS.md](FOCUS.md) sets the order: current milestone **M1** (global head channel map). IoU-Net (item 2) and the grating study (item 4) are parked there.

**Roles.** Claude builds runners and runs smoke tests. Codex reviews designs, analyzes results and writes the next experiment prompt. Aryan launches full research runs. The research harness is not part of this workflow.

**Stage labels used below**

| Stage | Meaning | Evidence that it happened |
|---|---|---|
| Prompt being written | Codex is drafting the experiment prompt | no runner or protocol yet |
| Runner being built | Claude is writing the runner and protocol | runner/protocol exist, no passing smoke |
| Smoke passed | Ready for Aryan to launch | `smoke__*.json` with `pass: true` |
| Frozen | Rules, models or thresholds fixed before scoring | `frozen__*.json` or prespecified rules in the protocol |
| Scored | A score exists. Its evidence class is development, exploratory engineering or confirmation | `score*/score.json` |
| Reviewed | Codex's reading is in STATUS and the log | STATUS entry with links |

**Evidence classes.** *Development* means the data the rule was fitted or chosen on. It is debugging only. *Exploratory engineering* means frozen rules scored on a cohort that has already been studied. *Confirmation* means frozen rules scored on a registered cohort that was not used to choose them.

---

## 1. What are we working on now?

| | |
|---|---|
| **Problem** | Better boxes exist on transformed views of the same photo, but nothing we have tested can tell when to swap one in for the native box. The test setting is SSDLite level-0 type-5 detections, and the annotation-selected best view gains +0.06775 IoU ([score](../research/audit/phase_runs/phase_view_target_signal/score__v1/score.json)). |
| **Source idea** | Kass, Witkin and Terzopoulos, *Snakes: Active Contour Models* (1988), [web link](https://www.cs.princeton.edu/courses/archive/fall11/cos429/papers/kass_witkin_terzopoulos.pdf), no local PDF. We adapted only its image-energy term, as edge and inside–outside contrast cues for ranking fixed boxes. We do not fit a contour. |
| **Hypothesis** | Pixel evidence at a candidate box's boundary predicts whether a view box beats the native box, beyond detector confidence and agreement between views. |
| **Latest experiment** | `phase_view_rank_budget` v1. The frozen base ranker (confidence + agreement) and the base+combined ranker each switch the same share of detections. |
| **Status** | **Scored (exploratory engineering), 2026-12-04.** Results are in STATUS. The predeclared reading points to a localization-quality signal, with IoU-Net next. Codex reviewed the score and supplied the IoU-Net build prompt. |
| **Running now** | Nothing. No research process was running when this page was checked. |

**Pipeline for the current thread** (cohort: 103 exposed tuning images, 140 annotation-scored detections in 68 images)

| Experiment | Stage | Protocol | Runner | Frozen config | Latest score |
|---|---|---|---|---|---|
| `phase_view_rank_budget` | Scored (engineering v1), STATUS entry written | [protocol](../research/phase_protocols/phase_view_rank_budget.md) | [runner](../research/phase_view_rank_budget.py) | rules prespecified in the protocol; rankers from [`frozen__dev_v2.json`](../research/audit/phase_runs/phase_view_image_energy/frozen__dev_v2.json); [smoke](../research/audit/phase_runs/phase_view_rank_budget/smoke__v1.json) | [score__v1](../research/audit/phase_runs/phase_view_rank_budget/score__v1/score.json) |
| `phase_view_image_energy` | Scored (engineering v1), reviewed | [protocol](../research/phase_protocols/phase_view_image_energy.md) · [development](../research/phase_protocols/phase_view_image_energy_development.md) | [runner](../research/phase_view_image_energy.py) | [`frozen__dev_v2.json`](../research/audit/phase_runs/phase_view_image_energy/frozen__dev_v2.json) (replaces `dev_v1`, which froze a rounded margin) | [score__v1](../research/audit/phase_runs/phase_view_image_energy/score__v1/score.json) |
| `phase_view_selector` | Scored (engineering v1), reviewed | [protocol](../research/phase_protocols/phase_view_selector.md) | [runner](../research/phase_view_selector.py) | [`frozen__dev_v1.json`](../research/audit/phase_runs/phase_view_selector/frozen__dev_v1.json) | [score__v1](../research/audit/phase_runs/phase_view_selector/score__v1/score.json) |
| `phase_view_target_signal` | Scored (engineering v1), reviewed | [protocol](../research/phase_protocols/phase_view_target_signal.md) | [runner](../research/phase_view_target_signal.py) | [`frozen__v1.json`](../research/audit/phase_runs/phase_view_target_signal/frozen__v1.json) | [score__v1](../research/audit/phase_runs/phase_view_target_signal/score__v1/score.json) |
| Localization-quality signal (IoU-Net) | Prompt ready; implementation pending | none | none | none | none |

The runners and protocols above are frozen. Do not edit them. Write a new tag or a new study instead.

---

## 2. What did we learn?

Most recent first. Each line comes from the linked score file. Intervals are 95% image bootstraps unless noted. "Practical" means an IoU gain whose lower bound clears +0.005.

| Result | Cohort | Decisive comparison | Class | Limitations | Evidence |
|---|---|---|---|---|---|
| **The pixel cue's ranking gain did not reach a practical IoU gain.** At matched 20% coverage, base+combined beat base; neither beat native by a practical margin. | 6,562 L0T5 detections; 140 scored in 68 exposed images | full − base +0.00767 [+0.00075, +0.01516]; full vs native +0.00644 [−0.00347, +0.01839]; base vs native −0.00123 [−0.01050, +0.00981]. Harmful switches: 21/45 for full, 25/49 for base. Full captured 9.5% of the oracle gain. | Exploratory engineering | The cohort was studied in three earlier runs. Cohort-wide quotas are a diagnostic, not a deployable rule. Most of full − base comes from detections that only one ranker switched. Only three detections got different boxes from both. The matched-count sensitivity was inconclusive (+0.00483 [−0.00103, +0.01111]). | [score](../research/audit/phase_runs/phase_view_rank_budget/score__v1/score.json) |
| **Pixel-only switching did not advance. Adding the combined cue to confidence and agreement improved ranking slightly.** | 140 scored / 68 exposed images | Frozen diagnostic −0.00579 [−0.02287, +0.01059], with 25 of 45 switches harmful. Concordance rose from 0.595 to 0.639, +0.04436 [+0.00003, +0.08871] (134 detections, 67 images). | Exploratory engineering; the concordance result is secondary | Development supported no rule (21 detections). The lower bound is barely above zero. The combined cue alone had concordance 0.529. | [score](../research/audit/phase_runs/phase_view_image_energy/score__v1/score.json) |
| **Switching on confidence and agreement missed.** | 140 / 68 | −0.00039 [−0.00559, +0.00370] with 27 switches. The oracle gained +0.06775. | Exploratory engineering | Development supported no rule, so a locked diagnostic was carried forward. | [score](../research/audit/phase_runs/phase_view_selector/score__v1/score.json) |
| **Useful view boxes exist, but they are poorly selected.** | 140 / 68 | The best view chosen with annotations gained +0.06775 [+0.05021, +0.08740]. The frozen scale1.25 policy gave −0.01163 [−0.02982, +0.00633]. Score-weighted fusion gave +0.00837 [−0.00446, +0.02195]. Confidence concordance was 0.595 [0.544, 0.644]. | Exploratory engineering | The oracle uses annotations, so it is an upper bound, not a policy. | [score](../research/audit/phase_runs/phase_view_target_signal/score__v1/score.json) |
| **Late regression-head edits have the most leverage.** The advantage held under ReLU6-range and matched-support controls. | 507 annotation-guided targets / 103 exposed tuning images | Common budget: late +0.0655, middle +0.0355, early +0.0128. Late minus middle under controls was +0.03291 [0.0291, 0.0371]. | Exploratory engineering (annotation-guided) | The test fixes the anchor and decodes geometry only. Fresh-image confirmation and full-detector outcomes are open. | [v1](../research/audit/phase_runs/phase_site_leverage/evaluation__v1/score.json) · [controls](../research/audit/phase_runs/phase_site_leverage_controls/evaluation__v1/score.json) |
| **Reference-aware hinge steering reduced width error.** | 25 registered pairs, then 36 secondary pairs | Relative width MSE −3.04% [1.54, 4.97] (primary) and −0.91% [0.58, 1.29] (replication) versus no shift | Confirmation (registered; the photos had prior use in other work) | The target is the native detector's own width, not annotations. Clean AP was not measured. | [primary](../research/audit/phase_runs/phase_hinge_reference_steer/evaluation__v1/score.json) · [replication](../research/audit/phase_runs/phase_hinge_reference_steer/replication__v1/score.json) |

Earlier confirmation-grade results are in STATUS. They include the FCOS 1.2× resize confirmation, the fresh ROME oracle confirmation and the MOT17 phase transfer. None of them were inputs to the current thread.

---

## 3. What do we do next?

Ordered by urgency. Each item gives the question, what it needs, and what result would move it forward or make us change course.

| # | Item and stage | Question | Prerequisite | Advance if | Pivot if |
|---|---|---|---|---|---|
| **1** | **Matched-coverage review complete** | Did pixel evidence improve box replacement? | Complete. See the [engineering score](../research/audit/phase_runs/phase_view_rank_budget/score__v1/score.json). | The augmented ranker beat the base ranker. The lower bound versus native missed the +0.005 advancement criterion. | Proceed to item 2. |
| **Next** | **Global head channel map** · runner built, smoke pending | Which channels carry each head output, and how much of level-0 type-5 width does channel 229 carry? | Aryan runs the [smoke and run](REPRODUCIBILITY.md#global-head-channel-map) on tuning [0:500]. No new images. | 229's share interval gives `minor_lever`, `major_lever` or `intermediate` ([protocol](../research/phase_protocols/head_channel_map.md)). The top-ranked width channels become the next circuit target. | If the split-half ranking is unstable (ρ < 0.8), the map is image-dependent: report it, and use a larger registered cohort before nominating channels. |
| **2** | **Localization-quality prediction (IoU-Net)** · prompt ready | Can box-aligned detector features add localization signal beyond the existing candidate features? | Give Claude the IoU-Net build prompt. First audit an image-disjoint fit cohort outside the 103 engineering images, within tuning. Reserved slices stay sealed. | Compare both scorers on identical candidates. Test ranking and gain versus native on the existing exploratory engineering cohort. Require the lower bound to clear +0.005 for practical advancement. | If the fit cohort is too small, stop at feasibility. If the added features show no clear ranking value, record the result before moving to item 3. |
| 3 | **ACDC-style circuit test for a reproducible detector response** · queued, no prompt | Does a pruned graph of detector taps reproduce one specific signed response on separate images? | Codex picks a response that already replays exactly. One option is the channel-229 type-5 width with its eight-channel shortlist. Separate images must be registered. Earlier work: [greedy channel pruning](../research/audit/phase_runs/phase_circuit_search__acdc_v2/measure_new/report.md) (2026-12-02, retrospective). | Three conditions on separate images: (1) the pruned graph clears the preregistered pooled R² of 0.8, with within-image R² reported alongside; (2) it beats random graphs of equal size; (3) restoring the removed edges recovers the response. | If the graph beats the controls but misses the bar, report it as a ranking, not a circuit. If pooled and within-image R² disagree, it is tracking differences between photos. |
| 4 | **Grating and downsampling study (renormalization-group reading)** · queued after item 3 | Which controlled grating structures survive SSDLite's stride-2 stages, and which depend on where the sampling grid falls? | Item 3 is defined. The existing [two-grating phase engine](REPRODUCIBILITY.md#two-grating-relative-phase-engine-smoke-complete-unseen-phase-evaluation-pending) is reused. Periods and phases are registered before scoring. | A sampling-based prediction of which periods and phases persist, frozen in advance, holds on held-out periods and phases. | If responses depend on the grid at every scale, drop the renormalization framing and keep the gratings for the FCOS scale question. |

**Other open threads (parked).** Details are in STATUS.
- SSDLite confirmation on unexposed images is blocked: the registration audit found no clean cohort.
- The FCOS person/context factorial is built but stays exploratory after the compositing sensitivity test.
- The FCOS frozen-gate tower replay was scored on development, and no follow-up has been queued.

---

## 4. What papers do we have?

The full inventory, with all queues, is in [READING_QUEUES.md](../research/papers/READING_QUEUES.md). PDF links are local files that git ignores, so a new checkout must restore them from the [catalog](../research/papers/cross_field/index.json).

| Paper | Local copy | Status | What it could drive |
|---|---|---|---|
| Kass, Witkin, Terzopoulos, *Snakes* | [web](https://www.cs.princeton.edu/courses/archive/fall11/cos429/papers/kass_witkin_terzopoulos.pdf) | **Applied; thread closing** | `phase_view_image_energy` and `phase_view_rank_budget` (above) |
| Jiang et al., *IoU-Net* | [PDF](../research/papers/cross_field/iou_net_2018.pdf) | **Next to apply** (item 2) | Predict IoU per candidate box separately from class confidence. Rank native and view boxes by predicted IoU, then compare concordance with 0.595 (base) and 0.639 (base+combined). |
| He et al., *Bounding Box Regression With Uncertainty* | [web](https://openaccess.thecvf.com/content_CVPR_2019/html/He_Bounding_Box_Regression_With_Uncertainty_for_Accurate_Object_Detection_CVPR_2019_paper.html) | Queued (item 2) | Use per-edge variance as an alternative quality signal, and variance-weighted voting as a fusion baseline next to score-weighted fusion. |
| Warfield et al., *STAPLE* | [web](https://pmc.ncbi.nlm.nih.gov/articles/PMC1283110/) | Queued (item 2) | Check residual correlations between view families before weighting views by reliability. |
| Smith and Wallis, *Forecast combination puzzle* | [web](https://onlinelibrary.wiley.com/doi/10.1111/j.1468-0084.2008.00541.x) | Queued (item 2) | Keep native and equal-family fusion as baselines against any fitted weights. |
| Angelopoulos et al., *Learn then Test* | [web](https://arxiv.org/abs/2110.01052) | Queued (after item 2 shows signal) | Calibrate the switch threshold for risk on a separate calibration cohort. |
| Conmy et al., *ACDC* | [PDF](../research/papers/mech_interp/Conmy_2023_ACDC_Automated_Circuit_Discovery.pdf) · [library copy](Study-Library/Research-Papers/5-Causal-Interventions-and-Patching/03%20ACDC%20-%20Towards%20Automated%20Circuit%20Discovery.pdf) | Queued (item 3); adapted once before in `phase_circuit_search` | Edge-pruned graph of detector taps, compared with equal-size random graphs |
| Wang et al., *IOI circuit* | [PDF](../research/papers/mech_interp/Wang_2022_IOI_Circuit_GPT2.pdf) | Queued (item 3) | Necessity and sufficiency checks for the pruned graph |
| Mehta and Schwab, *Variational RG*; Gong and Xia, *RG correspondence* | [PDF](../research/papers/mech_interp/Mehta_Schwab_2014_Variational_RG_Deep_Learning.pdf) · [PDF](../research/papers/mech_interp/Gong_Xia_2022_Rigorous_RG_Deep_Learning.pdf) | Queued (item 4) | Grating survival through downsampling versus dependence on the sampling grid |
| Pasqualetti et al., *Controllability metrics*; *Actuator placement* | [PDF](../research/papers/cross_field/controllability_metrics_pasqualetti2014.pdf) · [PDF](../research/papers/cross_field/actuator_placement_2019.pdf) | Applied through the reading queue | The queue's equal-budget site comparison became `phase_site_leverage`. |
| Everything else in the queues | see [READING_QUEUES.md](../research/papers/READING_QUEUES.md) | Background | Use it when a result matches a queue's failure pattern. |
