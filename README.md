# Concept Writing Lab

**Aryan Sinha** · Independent research in computer vision

Can a frozen detector learn a new class from a few examples while keeping every existing output unchanged? The goal is to compute the new parameters directly, with zero optimizer steps at enrollment. This remains an open research problem.

## [Discovery Engine](showcase/discovery-engine/README.md)

The engine searches for short programs that turn examples into scoring rules. One formula scored **95.72%** on fresh synthetic examples, yet changing the coordinate origin exposed a shortcut. The [worked example](showcase/discovery-engine/README.md#a-high-scoring-shortcut) explains how a ranking can reverse even when the original network’s outputs stay fixed.

Across the two main synthetic tasks at 20,000 evaluations, 91 of 224 selections passed the performance criteria. Separate checks flagged 85 of those 91 as shortcuts. The [study report](showcase/discovery-engine/README.md) covers the experimental design, four tasks, numerical limitations and the limits of these diagnostics.

[Seed-level data](showcase/discovery-engine/v2-seeds.csv) · [Main study](showcase/discovery-engine/m1__report.json) · [Transfer study](showcase/discovery-engine/m1t__transfer_report.json) · [Reproduce the tables](showcase/discovery-engine/README.md#evidence-and-reproducibility)

**V3 update · 26 December 2026** — The [recognition study](showcase/discovery-engine/V3.md) has started. It tests whether the judge can tell a correct rule from a program that fails under rare conditions. Results are pending.

## [Why a ten-point gain disappeared](showcase/README.md)

On two frozen YOLO models, changing where a classifier looked improved a box-versus-photo ranking by **9.80 and 10.98 percentage points**. Shuffling donor labels reproduced most of the individual gains. Changing both location selection and scoring made the ranking worse. The [case study](showcase/README.md) explains why selecting a weaker distractor can look like better recognition.

[64 fold results](showcase/folds.csv) · [Check the arithmetic](showcase/check_folds.py) · [Research decisions](showcase/DECISIONS.md)

## Explore the project

| Question | Start here |
|---|---|
| How does the search distinguish a useful rule from a shortcut? | [Discovery Engine](showcase/discovery-engine/README.md) |
| How does a detector turn a feature into a bounding box? | [SSDLite handbook](notes/handbook/00-start-here.html) and [detector code](detector/) |
| Which feature channels drive a detector output? | [Channel mapping protocol](research/phase_protocols/head_channel_map.md) and [detector microscope](research/microscope/README.md) |
| What did the intervention studies measure? | [Experimental code](research/) and [evidence guide](research/audit/README.md) |
| What decisions shaped the earlier detector studies? | [Dated research log](notes/RESEARCH_LOG.md), [detector status](notes/STATUS.md) and [notes index](notes/INDEX.md) |
| How did this project begin? | [MinAtar Breakout replication](breakout_replication/README.md) |
| Where are the supporting tools? | [Fine-tuning comparisons](comparison/), [tracking](tracking/) and [research workflows](skills/) |

## Earlier detector finding

In SSDLite, adding the effects of inputs 53 and 72 before ReLU6 predicted channel 229’s contribution to a particular anchor’s width under fixed-anchor swaps. Other channels could outweigh it and reverse the full head’s response. The [evaluation summary](research/audit/channel229_hinge_v1_summary.md) records the previously exposed image split and the limits of this claim.

## Access and reproducibility

To check the Discovery Engine tables, download the [CSV](showcase/discovery-engine/v2-seeds.csv) and use the standard-library Python example in the report. The engine implementation and private evaluation material are outside this release.

The [evidence guide](research/audit/README.md) explains how to fetch just the engine study or obtain the full detector archive. Detector replay may require local datasets and pretrained checkpoints. See [environments, data splits and provenance](notes/REPRODUCIBILITY.md).
