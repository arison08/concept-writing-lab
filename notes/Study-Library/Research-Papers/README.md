# Research papers

Papers related to understanding, reproducing, and editing trained models without retraining. Read them after the foundations in `../D2L Study Guide.pdf`.

## 1. Model editing: changing a trained model's behavior by writing weights directly

ROME (01) is the method behind the project's shared-row edit. Read 04 next: it applies the same rank-one idea to an image classifier, which is closest to the detector setting. 03 does the same for an image generator.

## 2. Training-free weight methods: improving models by combining or changing weights

Task arithmetic, model soups, and TIES-merging improve models by adding or averaging weights with no gradient steps. Git Re-Basin explains why two networks can compute the same function with permuted channels. 05 and 06 are the two papers summarized in `research/paper_notes.md`.

## 3. Writing programs into weights

RASP describes a small programming language for what a transformer computes. Tracr compiles RASP programs into actual transformer weights, which is the clearest example of setting weights by hand to produce a chosen computation.

## 4. Vision units and circuits

How individual channels in vision networks are studied: feature visualization (01), Network Dissection (02, the method behind the dissection track), unit-level interventions (03, 04), Grad-CAM (05), and linear probes (06).

## 5. Causal interventions and activation patching

The methods behind the donor/recipient swaps: causal mediation (01), a full circuit traced with patching (02), automated circuit discovery (03), and two guides to running and interpreting patching correctly (04, 05).

## 6. Features, superposition, and steering

Why one channel can carry several features (01), sparse autoencoders for separating them (02), changing behavior by adding activation directions without optimization (03, 04), and a survey of open problems (05).

## Not included

The Distill Circuits thread ("Zoom In: An Introduction to Circuits", distill.pub/2020/circuits) and Anthropic's transformer-circuits papers are web articles, not PDFs. Read them online.
