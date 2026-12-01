# Ideas from other fields for the detector problems

Written 1 December 2026 from a web-wide search. Each entry was read at the level of its abstract or summary; check the full paper before building on it. Companion to [optics_and_signal_reading.md](optics_and_signal_reading.md), which already covers multisine system identification, Adelson–Bergen energy models, anti-aliasing, transmission matrices, active subspaces, SINDy and frequency tagging.

## The five open problems this search targets

| # | Problem | What we measured |
|---|---|---|
| P1 | **Hidden gate state** | Width depends on which gates are already open; pixel models did worse than a constant |
| P2 | **Early mixing** | Two gratings' interaction first appears around block 2 and channel 229 mostly passes it along; superposition at b12 fails |
| P3 | **No compact circuit** | Class scores needed about 64 upstream inputs to explain about 90% of the variation |
| P4 | **Reach limit** | Edits to inputs 53/72 reach about a quarter of the needed correction, and almost none of the score |
| P5 | **Box and score are complements** | Fixing both rescues far more small objects than the sum of either alone |

## Strongest leads (tractable with existing tools)

### 1. "The gates are the information": neural path features (deep learning theory) — P1

Lakshminarayanan and Singh split a ReLU network into which gates are on (*path features*) and the weights along active paths (*path values*); the output is their inner product. On MNIST and CIFAR-10 almost all of the learned information sat in the gate pattern. [Paper](https://arxiv.org/abs/2006.10529) ([PDF](papers/cross_field/path_features_lakshminarayanan2020.pdf)) · [Follow-up on duality](https://arxiv.org/pdf/2110.03403) ([PDF](papers/cross_field/relu_duality_lakshminarayanan2021.pdf))

**Why it fits.** Our input-72 results say the same thing locally: knowing the eight starting gates cut small-change width error from 0.060 to 0.023, and pixels could not supply them.

**Experiment.** Freeze every ReLU mask and Hardswish slope in the backbone at the control image. The detector then becomes an exact linear map from pixels to width *for that location*. Compare its predictions with the measured responses to small edits. If it works, the pixel problem splits into two smaller problems: predicting the gate pattern, and applying a known linear map. Report how prediction error grows with the number of gates that flip between control and edit (Hamming distance of gate patterns).

Related mathematics: [tropical geometry of deep neural networks](https://arxiv.org/abs/1805.07091) ([PDF](papers/cross_field/tropical_geometry_zhang2018.pdf)) (see also [a tropical approach to piecewise-linear activations](https://arxiv.org/abs/1805.08749) ([PDF](papers/cross_field/tropical_approach_charisopoulos2018.pdf))) treats each gate pattern as a linear region (a polytope); the region boundaries an edit crosses are exactly where linear prediction must fail. [Gated deep linear networks](https://proceedings.mlr.press/v162/saxe22a.html) ([PDF](papers/cross_field/gated_linear_networks_saxe2022.pdf)) are the analytically solvable version of "linear given the gates".

### 2. Global versus specific epistasis (genetics) — P2

Geneticists face our four-arm interaction exactly: the effect of two mutations together minus their separate effects. A large literature shows that much apparent interaction is *global epistasis*, an additive latent trait passed through one monotone nonlinearity, rather than a specific pairwise interaction. [Detecting high-order epistasis in nonlinear maps](https://pmc.ncbi.nlm.nih.gov/articles/PMC5340324/) ([PDF](papers/cross_field/high_order_epistasis_sailer2017.pdf)) · [Global epistasis model](https://pmc.ncbi.nlm.nih.gov/articles/PMC6094095) ([PDF](papers/cross_field/global_epistasis_model_2018.pdf)) · [The simplicity of protein sequence–function relationships (global plus specific epistasis)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10508729) ([PDF](papers/cross_field/global_specific_epistasis_2023.pdf))

**Why it fits.** Our frequency-tagging result has this shape: at the filter, 99.5% of the mixed energy is the upstream interaction times the Hardswish slope. The block-2 replay (R² 0.58 → 0.85 with the exact ReLUs) says the mixing is mostly "global" at block 2.

**Experiment.** At each block boundary, fit two models of the four-arm interaction over the phase grid: (a) global: the channel's own activation applied to additively combined inputs; (b) global plus a sparse set of specific channel–channel terms. The layer where (b) first beats (a) is where specific mixing is created; the remaining 15% after block 2 may live there.

The protein-science version is the *double-mutant cycle*: the coupling energy is ΔΔG(AB) − ΔΔG(A) − ΔΔG(B). [Coevolution-based inference of amino acid interactions underlying protein function](https://doi.org/10.7554/eLife.34300) ([PDF](papers/cross_field/deep_coupling_scanning_elife34300.pdf)) uses many such cycles to map *networks* of couplings across a protein. That is a template for mapping which of the 112 projection inputs couple with each other.

### 3. Bicoherence: the standard test for quadratic phase coupling (signal processing) — P2

The bispectrum detects when the phase at f₁ + f₂ is locked to φ₁ + φ₂, the signature of a quadratic nonlinearity. Bicoherence normalises it to [0, 1]. The gravitational-wave community warns that raw bicoherence gives false positives and fixes it with a phase-randomisation null. [Bicoherence](https://en.wikipedia.org/wiki/Bicoherence) · [Gravitational-wave false-positive control](https://arxiv.org/abs/2401.17495) ([PDF](papers/cross_field/bicoherence_gravitational_waves_2024.pdf)) · [Cross-bicoherence with FDR (neuroscience)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11372163/) ([PDF](papers/cross_field/cross_bicoherence_neuro_2024.pdf)) · [Turbulence triads and biphase](https://arxiv.org/pdf/2511.13566) ([PDF](papers/cross_field/turbulence_triads_bispectrum.pdf))

**Experiment.** Add a bicoherence statistic and a phase-randomised null to the frequency-tagging analyzer for the 5 × 5 grid. Our mixed (±1, ±1) coefficients become a normalised, significance-tested coupling per unit, comparable across taps and amplitudes. The *biphase* (the coupling's phase) should be stable across images if the same circuit produces it.

### 4. Controllability and actuator placement (control theory) — P4

For a linear system, the controllability Gramian gives the minimum energy needed to reach any target state; its smallest eigenvalues identify directions that are reachable only at large cost. Network-control work asks which nodes to use as *actuators* to make targets cheap. [Controllability metrics for networks](https://arxiv.org/pdf/1308.1201) ([PDF](papers/cross_field/controllability_metrics_pasqualetti2014.pdf)) · [Actuator placement](https://arxiv.org/pdf/1903.08120) ([PDF](papers/cross_field/actuator_placement_2019.pdf)) · [Nonlinear minimum-energy control](https://arxiv.org/pdf/2603.17933) ([PDF](papers/cross_field/nonlinear_min_energy_control_2026.pdf))

**Why it fits.** "Inputs 53/72 reach a quarter of the correction" is a statement about a badly placed actuator.

**Experiment.** We already have exact Jacobians from each tap to the four box offsets and the class logit. For each candidate layer (and channel set), form the Gramian over the 689 required corrections and compute the energy needed to reach each one. Rank layers by required energy: this answers *where* an edit could plausibly supply both box and score, before building any edit.

The verification field offers a provable version: [reachable-set analysis with hybrid and polynomial zonotopes](https://arxiv.org/pdf/2503.10840) ([PDF](papers/cross_field/hybrid_zonotope_cnn_reachability_2025.pdf)) ([polynomial zonotopes](https://arxiv.org/pdf/2207.02715) ([PDF](papers/cross_field/polynomial_zonotopes_kochdumper2022.pdf))) computes the set of outputs reachable from a bounded input set, including nonlinear layers.

### 5. Synergy reference models and isoboles (pharmacology) — P5

Drug-combination research has spent decades defining "more than expected together". Its two standard null models are *Bliss independence* (probabilistic: combined success = 1 − (1 − p_A)(1 − p_B)) and *Loewe additivity* (dose-equivalence; plotted as isoboles). [Additive dose response models: defining synergy](https://doi.org/10.3389/fphar.2019.01384) ([PDF](papers/cross_field/drug_synergy_reference_models_2019.pdf))

**Why it fits.** Our box-plus-score result (+859 matches together against +532 summed) used an additive null. Recovery is a probability-like outcome, so Bliss is the more natural baseline. The α × δ dose grid is literally an isobologram.

**Experiment (records only, no new runs).** Re-score the saved factorial and dose grids against Bliss and Loewe nulls, and draw isoboles of equal recovery. If the isoboles bow inward, box and score are true complements by pharmacology's standard. This sharpens the claim that a repair must move both.

### 6. Sparse Fourier interactions over channel masks (interpretability and compressed sensing) — P3

SPEX treats which input features are kept or masked as a Boolean vector and recovers a *sparse Walsh–Fourier* expansion of the output, scaling to about 1,000 features with a channel-decoding algorithm. Genetics uses the same idea for fitness landscapes ([Epistatic Net](https://pmc.ncbi.nlm.nih.gov/articles/PMC8410946) ([PDF](papers/cross_field/epistatic_net_2021.pdf)), [compressed sensing of epistasis](https://pmc.ncbi.nlm.nih.gov/articles/PMC8740588) ([PDF](papers/cross_field/compressed_sensing_epistasis_2021.pdf))). [SPEX](https://arxiv.org/abs/2502.13870) ([PDF](papers/cross_field/spex_sparse_interactions_2025.pdf)) · [Code](https://github.com/basics-lab/spectral-explain)

**Why it fits.** Our ranking of upstream inputs was by single-input magnitude, and the residual-greedy ranking did not help. If the class signal is carried by *groups* that act together, a sparse interaction expansion over masks of the 112 inputs (or 672 head channels) could find a compact description that single-input rankings miss.

Caveat from genetics: [global epistasis makes the Walsh spectrum dense](https://arxiv.org/pdf/2305.03136) ([PDF](papers/cross_field/global_epistasis_dense_spectra_2023.pdf)). Remove the global nonlinearity first (lead 2), then look for sparse specific terms.

## Further ideas, by field

**Harmonic analysis.** Mallat and colleagues show that a ReLU applied to (complex) filter outputs acts as a *phase transformation* with a sparse representation over phase harmonics kφ. That is a mathematical account of which mixed harmonics a rectifier creates from oriented, quadrature-like early filters. [Phase harmonic correlations and CNNs](https://arxiv.org/abs/1810.12136) ([PDF](papers/cross_field/phase_harmonics_mallat2018.pdf)) · [Phase collapse in neural networks](https://ar5iv.labs.arxiv.org/html/2110.05283) ([PDF](papers/cross_field/phase_collapse_guth2021.pdf)). *Test:* find quadrature-like filter pairs in blocks 1–2 and check whether the block-2 interaction is predicted by their phase harmonics.

**Visual neuroscience.** The [convolutional subunit (LN-LN) model](https://pmc.ncbi.nlm.nih.gov/articles/PMC4635132) ([PDF](papers/cross_field/subunit_model_vintch2015.pdf)) — one shared filter, a nonlinearity, then a weighted pool and a second nonlinearity — beat standard models of V1 cells. Its structure matches "mix early, then pass along". *Test:* fit it to input 53's grating and natural-edit responses as a replacement for the pixel formulas that failed.

**Nonlinear circuits and control.** The *describing function* gives a nonlinearity's gain for a sinusoid as a function of amplitude. The two-sinusoid and *incremental* describing functions give the gain to a small sinusoid in the presence of a large one. That is precisely centre-response-under-surround. [MIT notes (Gelb ch. 5)](https://ocw.mit.edu/courses/16-30-estimation-and-control-of-aerospace-systems-spring-2004/31381c04afcbfed96604672917330cf5_gelb_ch5_ocr.pdf) ([PDF](papers/cross_field/describing_functions_gelb_ch5.pdf)) · [Volterra approach to oscillators](https://www2.eecs.berkeley.edu/Pubs/TechRpts/1981/ERL-m-81-21.pdf) ([PDF](papers/cross_field/volterra_oscillators_berkeley1981.pdf)). *Test:* measure input 53's gain to a weak centre grating as a function of surround contrast; compare the curve with a describing-function prediction from the block-8/9 operations.

**Volterra series.** The second-order Volterra kernel is the pairwise-interaction term; CNNs can be read as truncated Volterra convolutions with low-rank second-order kernels. [CNNs from the Volterra perspective (JMLR)](https://arxiv.org/abs/2110.09902) ([PDF](papers/cross_field/volterra_cnn_li2022.pdf)) · [Volterra neural networks](https://arxiv.org/pdf/1910.09616) ([PDF](papers/cross_field/volterra_neural_networks_2019.pdf)). Our two-grating grid measures slices of input 53's second-order kernel.

**Statistics (global sensitivity analysis).** Sobol indices from the functional-ANOVA decomposition split output variance into first-order and interaction parts. "Mean dimension" summarises how interactive a network is. [Mean dimension of neural networks](https://arxiv.org/pdf/2207.04890) ([PDF](papers/cross_field/mean_dimension_nn_2022.pdf)) · [Sobol tensor trains](https://arxiv.org/pdf/1712.00233) ([PDF](papers/cross_field/sobol_tensor_trains_2017.pdf)). *Test:* random joint patches of the eight width channels → first-order versus total Sobol indices, telling us how far an additive channel list can go before interactions dominate.

**Cooperative game theory.** [Shapley–Taylor](https://proceedings.mlr.press/v119/sundararajan20a.html) ([PDF](papers/cross_field/shapley_taylor_2020.pdf)) and [Faith-Shap](https://arxiv.org/abs/2203.00870) ([PDF](papers/cross_field/faith_shap_2022.pdf)) interaction indices give axiomatic pairwise and higher-order attributions; usable for small sets (inputs 53, 72 and the five omitted channels).

**Information theory.** [Partial information decomposition](https://ar5iv.labs.arxiv.org/html/2210.02996) ([PDF](papers/cross_field/pid_synergy_proca2022.pdf)) splits what two sources carry about a target into redundant, unique and synergistic parts. *Test:* how much information about width do inputs 53 and 72 carry synergistically (only together)?

**Causal inference.** [Distributed alignment search](https://arxiv.org/abs/2303.02536) ([PDF](papers/cross_field/distributed_alignment_search_2023.pdf)) learns a rotated subspace in which interchange interventions match a high-level causal variable. Our "64 inputs needed" may be one direction in a rotated basis; DAS would find it. A caveat paper: [the non-linear representation dilemma](https://arxiv.org/pdf/2507.08802) ([PDF](papers/cross_field/nonlinear_representation_dilemma_2025.pdf)).

**Replacement models.** [Attribution graphs with cross-layer transcoders](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) replace each nonlinear block by a sparse, interpretable one and trace circuits through it; SSDLite's 1 × 1 expansion layers are the natural place to try a transcoder.

**Detection engineering (the practical baselines any repair must beat).**
- [IoU-Net](https://arxiv.org/abs/1807.11590) ([PDF](papers/cross_field/iou_net_2018.pdf)): ranks boxes by predicted localization quality. In NMS this addresses the score–box mismatch behind our box × score result.
- [Normalized Wasserstein distance](https://arxiv.org/abs/2110.13389) ([PDF](papers/cross_field/nwd_tiny_objects_2021.pdf)): shows IoU is extremely sensitive to pixel offsets for tiny boxes, which fits our 2 px α = 0.5 corrections. NWD can replace IoU in assignment and NMS.
- [ATSS](https://arxiv.org/abs/1912.02424) ([PDF](papers/cross_field/atss_2020.pdf)): identifies training-sample assignment as the key difference between detector families, a likely training-side cause of the 949 misses with no usable box.
- [SAHI slicing](https://arxiv.org/abs/2202.06934) ([PDF](papers/cross_field/sahi_2022.pdf)): adds 5–7 AP on small objects with no retraining, so it is a cheap baseline to compare against.

**Model editing in vision.** [Rewriting a classifier's prediction rules](https://arxiv.org/abs/2112.01008) ([PDF](papers/cross_field/editing_classifier_santurkar2021.pdf)) edits one layer so a concept's representation maps to another and generalises beyond the edited examples, a rule-level alternative to our per-anchor edits.

**Designing the input instead of the model.** [Unadversarial examples](https://arxiv.org/abs/2012.12235) ([PDF](papers/cross_field/unadversarial_examples_2021.pdf)) optimise objects so a model recognises them confidently. *Use:* optimise a pixel patch on a missed small object to see what the detector "wants", which gives a pixel-side upper bound on reach to compare with our activation-side quarter.

**Experimental design.** [Controversial stimuli](https://arxiv.org/abs/1911.09288) ([PDF](papers/cross_field/controversial_stimuli_2020.pdf)) synthesise inputs on which two models disagree most. Instead of fixed grids, synthesise gratings where the b12 engine and a block-2 account disagree most; a few such stimuli can discriminate models more cheaply than a full grid.

**Physics.** [The Principles of Deep Learning Theory](https://arxiv.org/abs/2106.10165) ([PDF](papers/cross_field/deep_learning_theory_roberts_yaida.pdf)) treats interactions between neurons as finite-width corrections in a 1/n expansion. It is mostly theoretical here, but it offers a language for why interactions grow with depth-to-width ratio.

## Suggested order

1. **Records only, cheapest:** Bliss/Loewe isoboles on the saved factorial and dose grids (lead 5).
2. **Bicoherence:** bicoherence and a phase-randomised null in the analyzer, before the 5 × 5 grid is scored (lead 3).
3. **Gates frozen:** the all-gates-frozen linear map, and error against gate-pattern Hamming distance (lead 1).
4. **Where to edit:** the Gramian energy per layer for the 689 required corrections (lead 4).
5. **Layer by layer:** global-versus-specific epistasis by layer on the existing CUDA phase records (lead 2).
6. **Compact circuits:** sparse Walsh interactions over input masks, after removing the global nonlinearity (lead 6).

## Paper library

All 44 papers are saved in [papers/cross_field/](papers/cross_field/) (about 158 MB). To re-download, run `python3 -I research/papers/fetch_cross_field.py`; `index.json` there records the source of each file. The attribution-graph article and the bicoherence overview are web pages only.

| idea | paper | local PDF |
|---|---|---|
| 1. Gates as information | [Neural Path Features and Neural Path Kernel: the role of gates](https://arxiv.org/pdf/2006.10529) | [path_features_lakshminarayanan2020.pdf](papers/cross_field/path_features_lakshminarayanan2020.pdf) |
| 1. Gates as information | [Disentangling deep neural networks with rectified linear units using duality](https://arxiv.org/pdf/2110.03403) | [relu_duality_lakshminarayanan2021.pdf](papers/cross_field/relu_duality_lakshminarayanan2021.pdf) |
| 1. Gates as information | [Tropical Geometry of Deep Neural Networks (Zhang, Naitzat, Lim)](https://arxiv.org/pdf/1805.07091) | [tropical_geometry_zhang2018.pdf](papers/cross_field/tropical_geometry_zhang2018.pdf) |
| 1. Gates as information | [A Tropical Approach to Neural Networks with Piecewise Linear Activations](https://arxiv.org/pdf/1805.08749) | [tropical_approach_charisopoulos2018.pdf](papers/cross_field/tropical_approach_charisopoulos2018.pdf) |
| 1. Gates as information | [The Neural Race Reduction: Dynamics of Abstraction in Gated Networks](https://arxiv.org/pdf/2207.10430) | [gated_linear_networks_saxe2022.pdf](papers/cross_field/gated_linear_networks_saxe2022.pdf) |
| 2. Global versus specific epistasis | [Detecting High-Order Epistasis in Nonlinear Genotype-Phenotype Maps (Sailer & Harms, Genetics 2017)](https://www.biorxiv.org/content/10.1101/072256v1.full.pdf) | [high_order_epistasis_sailer2017.pdf](papers/cross_field/high_order_epistasis_sailer2017.pdf) |
| 2. Global versus specific epistasis | [Inferring the shape of global epistasis (Otwinowski, McCandlish, Plotkin, PNAS 2018)](https://www.biorxiv.org/content/10.1101/278630v1.full.pdf) | [global_epistasis_model_2018.pdf](papers/cross_field/global_epistasis_model_2018.pdf) |
| 2. Global versus specific epistasis | [The simplicity of protein sequence-function relationships (bioRxiv 2023)](https://www.biorxiv.org/content/10.1101/2023.09.02.556057v1.full.pdf) | [global_specific_epistasis_2023.pdf](papers/cross_field/global_specific_epistasis_2023.pdf) |
| 2. Global versus specific epistasis | [Coevolution-based inference of amino acid interactions underlying protein function (eLife 2018; double-mutant cycles)](https://cdn.elifesciences.org/articles/34300/elife-34300-v2.pdf) | [deep_coupling_scanning_elife34300.pdf](papers/cross_field/deep_coupling_scanning_elife34300.pdf) |
| 3. Bicoherence | [Identifying noise transients from nonlinear couplings (bicoherence)](https://arxiv.org/pdf/2401.17495) | [bicoherence_gravitational_waves_2024.pdf](papers/cross_field/bicoherence_gravitational_waves_2024.pdf) |
| 3. Bicoherence | [Detection of quadratic phase coupling by cross-bicoherence and spectral Granger causality (Sci Rep 2024)](https://www.nature.com/articles/s41598-024-59004-8.pdf) | [cross_bicoherence_neuro_2024.pdf](papers/cross_field/cross_bicoherence_neuro_2024.pdf) |
| 3. Bicoherence | [Identification of triadic phase coupling in wall-bounded turbulence](https://arxiv.org/pdf/2511.13566) | [turbulence_triads_bispectrum.pdf](papers/cross_field/turbulence_triads_bispectrum.pdf) |
| 4. Controllability and reachability | [Controllability Metrics, Limitations and Algorithms for Complex Networks](https://arxiv.org/pdf/1308.1201) | [controllability_metrics_pasqualetti2014.pdf](papers/cross_field/controllability_metrics_pasqualetti2014.pdf) |
| 4. Controllability and reachability | [Actuator Placement for Optimizing Network Performance under Controllability Constraints](https://arxiv.org/pdf/1903.08120) | [actuator_placement_2019.pdf](papers/cross_field/actuator_placement_2019.pdf) |
| 4. Controllability and reachability | [Minimum-energy control of nonlinear control-affine systems](https://arxiv.org/pdf/2603.17933) | [nonlinear_min_energy_control_2026.pdf](papers/cross_field/nonlinear_min_energy_control_2026.pdf) |
| 4. Controllability and reachability | [Efficient Reachability Analysis for CNNs Using Hybrid Zonotopes](https://arxiv.org/pdf/2503.10840) | [hybrid_zonotope_cnn_reachability_2025.pdf](papers/cross_field/hybrid_zonotope_cnn_reachability_2025.pdf) |
| 4. Controllability and reachability | [Open- and Closed-Loop NN Verification using Polynomial Zonotopes](https://arxiv.org/pdf/2207.02715) | [polynomial_zonotopes_kochdumper2022.pdf](papers/cross_field/polynomial_zonotopes_kochdumper2022.pdf) |
| 5. Synergy reference models | [Additive Dose Response Models: Defining Synergy (Frontiers in Pharmacology 2019)](https://www.frontiersin.org/articles/10.3389/fphar.2019.01384/pdf) | [drug_synergy_reference_models_2019.pdf](papers/cross_field/drug_synergy_reference_models_2019.pdf) |
| 6. Sparse interactions | [SPEX: Scaling Feature Interaction Explanations for LLMs](https://arxiv.org/pdf/2502.13870) | [spex_sparse_interactions_2025.pdf](papers/cross_field/spex_sparse_interactions_2025.pdf) |
| 6. Sparse interactions | [Epistatic Net: spectral regularization with sparse epistasis (Nature Communications 2021)](https://europepmc.org/backend/ptpmcrender.fcgi?accid=PMC8410946&blobtype=pdf) | [epistatic_net_2021.pdf](papers/cross_field/epistatic_net_2021.pdf) |
| 6. Sparse interactions | [On the sparsity of fitness functions and implications for learning (Brookes, Aghazadeh, Listgarten, PNAS 2022)](https://escholarship.org/content/qt60c7m5gv/qt60c7m5gv.pdf) | [compressed_sensing_epistasis_2021.pdf](papers/cross_field/compressed_sensing_epistasis_2021.pdf) |
| 6. Sparse interactions | [Contrastive losses as generalized models of global epistasis](https://arxiv.org/pdf/2305.03136) | [global_epistasis_dense_spectra_2023.pdf](papers/cross_field/global_epistasis_dense_spectra_2023.pdf) |
| Harmonic analysis | [Phase Harmonic Correlations and Convolutional Neural Networks](https://arxiv.org/pdf/1810.12136) | [phase_harmonics_mallat2018.pdf](papers/cross_field/phase_harmonics_mallat2018.pdf) |
| Harmonic analysis | [Phase Collapse in Neural Networks](https://arxiv.org/pdf/2110.05283) | [phase_collapse_guth2021.pdf](papers/cross_field/phase_collapse_guth2021.pdf) |
| Visual neuroscience | [A Convolutional Subunit Model for Neuronal Responses in Macaque V1](https://europepmc.org/backend/ptpmcrender.fcgi?accid=PMC4635132&blobtype=pdf) | [subunit_model_vintch2015.pdf](papers/cross_field/subunit_model_vintch2015.pdf) |
| Nonlinear circuits and Volterra series | [Gelb, Applied Optimal Estimation / describing functions, ch. 5 (MIT OCW)](https://ocw.mit.edu/courses/16-30-estimation-and-control-of-aerospace-systems-spring-2004/31381c04afcbfed96604672917330cf5_gelb_ch5_ocr.pdf) | [describing_functions_gelb_ch5.pdf](papers/cross_field/describing_functions_gelb_ch5.pdf) |
| Nonlinear circuits and Volterra series | [Volterra-series analysis of oscillators (Berkeley ERL M81/21)](https://www2.eecs.berkeley.edu/Pubs/TechRpts/1981/ERL-m-81-21.pdf) | [volterra_oscillators_berkeley1981.pdf](papers/cross_field/volterra_oscillators_berkeley1981.pdf) |
| Nonlinear circuits and Volterra series | [Toward Understanding CNNs from Volterra Convolution Perspective](https://arxiv.org/pdf/2110.09902) | [volterra_cnn_li2022.pdf](papers/cross_field/volterra_cnn_li2022.pdf) |
| Nonlinear circuits and Volterra series | [Volterra Neural Networks (VNNs)](https://arxiv.org/pdf/1910.09616) | [volterra_neural_networks_2019.pdf](papers/cross_field/volterra_neural_networks_2019.pdf) |
| Sensitivity analysis and game theory | [The Mean Dimension of Neural Networks: what causes the interaction effects?](https://arxiv.org/pdf/2207.04890) | [mean_dimension_nn_2022.pdf](papers/cross_field/mean_dimension_nn_2022.pdf) |
| Sensitivity analysis and game theory | [Sobol Tensor Trains for Global Sensitivity Analysis](https://arxiv.org/pdf/1712.00233) | [sobol_tensor_trains_2017.pdf](papers/cross_field/sobol_tensor_trains_2017.pdf) |
| Sensitivity analysis and game theory | [The Shapley Taylor Interaction Index](https://arxiv.org/pdf/1902.05622) | [shapley_taylor_2020.pdf](papers/cross_field/shapley_taylor_2020.pdf) |
| Sensitivity analysis and game theory | [Faith-Shap: The Faithful Shapley Interaction Index](https://arxiv.org/pdf/2203.00870) | [faith_shap_2022.pdf](papers/cross_field/faith_shap_2022.pdf) |
| Information theory and causal abstraction | [Synergistic information supports modality integration and flexible learning](https://arxiv.org/pdf/2210.02996) | [pid_synergy_proca2022.pdf](papers/cross_field/pid_synergy_proca2022.pdf) |
| Information theory and causal abstraction | [Finding Alignments Between Interpretable Causal Variables and Distributed Representations](https://arxiv.org/pdf/2303.02536) | [distributed_alignment_search_2023.pdf](papers/cross_field/distributed_alignment_search_2023.pdf) |
| Information theory and causal abstraction | [The Non-Linear Representation Dilemma](https://arxiv.org/pdf/2507.08802) | [nonlinear_representation_dilemma_2025.pdf](papers/cross_field/nonlinear_representation_dilemma_2025.pdf) |
| Detection engineering | [Acquisition of Localization Confidence for Accurate Object Detection (IoU-Net)](https://arxiv.org/pdf/1807.11590) | [iou_net_2018.pdf](papers/cross_field/iou_net_2018.pdf) |
| Detection engineering | [A Normalized Gaussian Wasserstein Distance for Tiny Object Detection](https://arxiv.org/pdf/2110.13389) | [nwd_tiny_objects_2021.pdf](papers/cross_field/nwd_tiny_objects_2021.pdf) |
| Detection engineering | [Bridging the Gap Between Anchor-based and Anchor-free Detection (ATSS)](https://arxiv.org/pdf/1912.02424) | [atss_2020.pdf](papers/cross_field/atss_2020.pdf) |
| Detection engineering | [Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection](https://arxiv.org/pdf/2202.06934) | [sahi_2022.pdf](papers/cross_field/sahi_2022.pdf) |
| Editing, input design and theory | [Editing a classifier by rewriting its prediction rules](https://arxiv.org/pdf/2112.01008) | [editing_classifier_santurkar2021.pdf](papers/cross_field/editing_classifier_santurkar2021.pdf) |
| Editing, input design and theory | [Unadversarial Examples: Designing Objects for Robust Vision](https://arxiv.org/pdf/2012.12235) | [unadversarial_examples_2021.pdf](papers/cross_field/unadversarial_examples_2021.pdf) |
| Editing, input design and theory | [Controversial stimuli: pitting neural networks against each other](https://arxiv.org/pdf/1911.09288) | [controversial_stimuli_2020.pdf](papers/cross_field/controversial_stimuli_2020.pdf) |
| Editing, input design and theory | [The Principles of Deep Learning Theory (book)](https://arxiv.org/pdf/2106.10165) | [deep_learning_theory_roberts_yaida.pdf](papers/cross_field/deep_learning_theory_roberts_yaida.pdf) |
