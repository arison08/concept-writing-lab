# Research decisions

**Aryan Sinha** · Concept Writing Lab

These decisions are recorded in the project’s research log. The dates and entry titles below identify the original records. The tradeoffs describe what each choice let the study establish.

## 7 December 2026 · Preserve a fresh evaluation set

**My choice.** For the FCOS follow-up, I chose the 300 already registered images over opening the next 1,000 images.

**Tradeoff.** That kept the larger set available for a future question. The follow-up could examine a mechanism on previously scored images, with no claim of independent confirmation.

*Record — FCOS aggregate route direction, evaluation cohort. The reserved index range was `[1500:2500]`.*

## 14 December 2026 · Define what counts as success

**My choice.** I set the goal of adding a concept to an ordinary pretrained network from a few labelled examples, with zero optimizer steps at enrollment and exact preservation of existing outputs.

**Tradeoff.** A fitted classifier or a second detector can help explain where the information lives. Even a strong result from one of those controls leaves the central question open. I also set an originality requirement for candidate methods.

*Records — Aryan sets the final research goal, and the project’s originality rule dated 14 December.*

## 23 December 2026 · Group related experiments

**My choice.** I requested faster grouped testing. The resulting design reused the same archived features and scores for ten checks of why rankings changed.

**Tradeoff.** Reuse saves fitting time and makes comparisons easier to trace. The ten checks share data and cannot count as ten independent replications.

*Record — Experiments 15–24 batched design.*

## How the evidence changed the project

On 25–26 December, a [controlled comparison](README.md) showed that changing where a detector looks could improve a ranking test even with shuffled donor labels. Using the adjustment for both location choice and scoring reduced win rates on both detectors. The project retired this candidate. This conclusion came from the later results.

## For the next decision

Record the date, decision owner, alternatives, evidence available at the time, choice and tradeoff. State what result would change the decision. Append the eventual outcome and its evidence separately so a reader can distinguish a prediction from a retrospective explanation.
