# Detector research reading queues

**Current status (2026-12-04):** see the [research dashboard](../../notes/DASHBOARD.md#4-what-papers-do-we-have). It lists the papers being applied, those queued for a specific problem and those kept as background, with the experiment each one could drive. Entries below are marked **[Applied]**, **[Next]** or **[Queued]**; unmarked entries are background.

These queues were written while the same-probe reference test was active. That test has since passed its primary criteria (R1–R3) on both cohorts; see the [research log](../../notes/RESEARCH_LOG.md). When a result misses its criteria, pick the queue that matches what the result actually shows. Start with the first two entries in that queue and use the rest if the comparison still leaves multiple explanations open.

For each follow-up, record the failure, the paper idea, the prediction on separate examples, the comparison that can distinguish explanations, and the stopping criterion. Use the established COCO split ledger before selecting data. See the [current research status](../../notes/STATUS.md) and the [earlier spatial-choice experiment](../phase_protocols/phase_hinge_spatial_choice.md).

## Cross-field queues

Each downloaded cross-field item appears in one queue. The PDF links refer to local files and may need to be restored in a new checkout. The [machine-readable catalog](cross_field/index.json) retains original source URLs. The [optics and signal processing notes](../optics_and_signal_reading.md) link the readings already connected to detector experiments.

### The local forecast gets the sign wrong

Compare the current gradient with a piecewise or low-order response model over a dose sweep. Freeze the model choice before checking whether it predicts the first sign reversal on separate tuning pairs.

- [Gelb, Applied Optimal Estimation / describing functions, ch. 5 (MIT OCW)](cross_field/describing_functions_gelb_ch5.pdf)
- [Volterra-series analysis of oscillators (Berkeley ERL M81/21)](cross_field/volterra_oscillators_berkeley1981.pdf)
- [Toward Understanding CNNs from Volterra Convolution Perspective](cross_field/volterra_cnn_li2022.pdf)
- [Volterra Neural Networks (VNNs)](cross_field/volterra_neural_networks_2019.pdf)
- [Tropical Geometry of Deep Neural Networks (Zhang, Naitzat, Lim)](cross_field/tropical_geometry_zhang2018.pdf)
- [A Tropical Approach to Neural Networks with Piecewise Linear Activations](cross_field/tropical_approach_charisopoulos2018.pdf)
- [Neural Path Features and Neural Path Kernel: the role of gates](cross_field/path_features_lakshminarayanan2020.pdf)
- [Disentangling deep neural networks with rectified linear units using duality](cross_field/relu_duality_lakshminarayanan2021.pdf)
- [The Neural Race Reduction: Dynamics of Abstraction in Gated Networks](cross_field/gated_linear_networks_saxe2022.pdf)

### The forecast is accurate and the allowed moves barely help

Check the best measured move first. If even that barely reduces the error, compare equal-budget interventions at different sites and measure which sites can reach the desired signed width change.

- **[Applied]** [Controllability Metrics, Limitations and Algorithms for Complex Networks](cross_field/controllability_metrics_pasqualetti2014.pdf)
- **[Applied]** [Actuator Placement for Optimizing Network Performance under Controllability Constraints](cross_field/actuator_placement_2019.pdf)
- [Minimum-energy control of nonlinear control-affine systems](cross_field/nonlinear_min_energy_control_2026.pdf)
- [Efficient Reachability Analysis for CNNs Using Hybrid Zonotopes](cross_field/hybrid_zonotope_cnn_reachability_2025.pdf)
- [Open- and Closed-Loop NN Verification using Polynomial Zonotopes](cross_field/polynomial_zonotopes_kochdumper2022.pdf)

### The effect changes across textures or backgrounds

Design paired probes that keep the target and edit budget fixed while varying one property, such as spacing, phase, or aperture. Test whether the same signed response rule survives that change.

- [Phase Harmonic Correlations and Convolutional Neural Networks](cross_field/phase_harmonics_mallat2018.pdf)
- [Phase Collapse in Neural Networks](cross_field/phase_collapse_guth2021.pdf)
- [A Convolutional Subunit Model for Neuronal Responses in Macaque V1](cross_field/subunit_model_vintch2015.pdf)
- [Detection of quadratic phase coupling by cross-bicoherence and spectral Granger causality (Sci Rep 2024)](cross_field/cross_bicoherence_neuro_2024.pdf)
- [Identifying noise transients from nonlinear couplings (bicoherence)](cross_field/bicoherence_gravitational_waves_2024.pdf)
- [Identification of triadic phase coupling in wall-bounded turbulence](cross_field/turbulence_triads_bispectrum.pdf)
- [Controversial stimuli: pitting neural networks against each other](cross_field/controversial_stimuli_2020.pdf)

### The parts work separately and fail when combined

Measure the single and joint interventions at matched dose. Compare their signed effects under the existing four-arm definition before deciding whether to test a different interaction model.

- [Additive Dose Response Models: Defining Synergy (Frontiers in Pharmacology 2019)](cross_field/drug_synergy_reference_models_2019.pdf)
- [The Mean Dimension of Neural Networks: what causes the interaction effects?](cross_field/mean_dimension_nn_2022.pdf)
- [Sobol Tensor Trains for Global Sensitivity Analysis](cross_field/sobol_tensor_trains_2017.pdf)
- [The Shapley Taylor Interaction Index](cross_field/shapley_taylor_2020.pdf)
- [Faith-Shap: The Faithful Shapley Interaction Index](cross_field/faith_shap_2022.pdf)
- [SPEX: Scaling Feature Interaction Explanations for LLMs](cross_field/spex_sparse_interactions_2025.pdf)
- [Synergistic information supports modality integration and flexible learning](cross_field/pid_synergy_proca2022.pdf)
- [Detecting High-Order Epistasis in Nonlinear Genotype-Phenotype Maps (Sailer & Harms, Genetics 2017)](cross_field/high_order_epistasis_sailer2017.pdf)
- [Inferring the shape of global epistasis (Otwinowski, McCandlish, Plotkin, PNAS 2018)](cross_field/global_epistasis_model_2018.pdf)
- [The simplicity of protein sequence-function relationships (bioRxiv 2023)](cross_field/global_specific_epistasis_2023.pdf)
- [Contrastive losses as generalized models of global epistasis](cross_field/global_epistasis_dense_spectra_2023.pdf)
- [Coevolution-based inference of amino acid interactions underlying protein function (eLife 2018; double-mutant cycles)](cross_field/deep_coupling_scanning_elife34300.pdf)
- [Epistatic Net: spectral regularization with sparse epistasis (Nature Communications 2021)](cross_field/epistatic_net_2021.pdf)
- [On the sparsity of fitness functions and implications for learning (Brookes, Aghazadeh, Listgarten, PNAS 2022)](cross_field/compressed_sensing_epistasis_2021.pdf)

### The effect is real but the channel shortlist does not transfer

Compare individual channels with a small jointly tested set at the same budget. Check the signed removal and restoration effects on separate images before assigning the set a role.

- [Finding Alignments Between Interpretable Causal Variables and Distributed Representations](cross_field/distributed_alignment_search_2023.pdf)
- [The Non-Linear Representation Dilemma](cross_field/nonlinear_representation_dilemma_2025.pdf)
- [Editing a classifier by rewriting its prediction rules](cross_field/editing_classifier_santurkar2021.pdf)
- [The Principles of Deep Learning Theory (book)](cross_field/deep_learning_theory_roberts_yaida.pdf)

See the activation-patching and vision-circuit reading lists below for intervention controls.

### Width improves and final detections do not

Carry the same edit through decoding, score filtering and NMS. Compare width error, box IoU, and detection metrics to identify the stage where the improvement disappears.

- [Acquisition of Localization Confidence for Accurate Object Detection (IoU-Net)](cross_field/iou_net_2018.pdf)
- [A Normalized Gaussian Wasserstein Distance for Tiny Object Detection](cross_field/nwd_tiny_objects_2021.pdf)
- [Bridging the Gap Between Anchor-based and Anchor-free Detection (ATSS)](cross_field/atss_2020.pdf)
- [Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection](cross_field/sahi_2022.pdf)
- [Unadversarial Examples: Designing Objects for Robust Vision](cross_field/unadversarial_examples_2021.pdf)
- [SSDLiteX: Enhancing SSDLite for Small Object Detection](ssdlitex_kang.pdf) · [source DOI](https://doi.org/10.3390/app132112001)

### Better boxes exist but the detector cannot reliably select them

- **[Next] Localization quality.** Jiang et al., [IoU-Net](cross_field/iou_net_2018.pdf), predicts localization quality separately from class confidence. He et al., [Bounding Box Regression With Uncertainty](https://openaccess.thecvf.com/content_CVPR_2019/html/He_Bounding_Box_Regression_With_Uncertainty_for_Accurate_Object_Detection_CVPR_2019_paper.html), estimates boundary uncertainty and uses it in box voting.
- **[Applied] Image evidence.** Kass, Witkin and Terzopoulos, [Snakes: Active Contour Models](https://www.cs.princeton.edu/courses/archive/fall11/cos429/papers/kass_witkin_terzopoulos.pdf), scores contours using image forces and shape constraints. Test whether image evidence around candidate boundaries predicts an IoU gain over native and adds information beyond class confidence and view agreement. Applied in `phase_view_image_energy` and `phase_view_rank_budget`: a small ranking gain, no practical IoU gain.
- **[Queued] Medical segmentation.** Warfield, Zou and Wells, [STAPLE](https://pmc.ncbi.nlm.nih.gov/articles/PMC1283110/), models different observer reliabilities when combining segmentations. Check view-family residual correlations before adapting observer weighting to correlated detections.
- **[Queued] Forecast combination.** Smith and Wallis, [A Simple Explanation of the Forecast Combination Puzzle](https://onlinelibrary.wiley.com/doi/10.1111/j.1468-0084.2008.00541.x), shows how finite-sample weight estimation can hurt fusion. Keep native and equal-family fusion as baselines for fitted weights.
- **[Queued] Decision calibration.** Angelopoulos et al., [Learn then Test](https://arxiv.org/abs/2110.01052), gives a calibration framework for controlling risk. Consider it once a localization score has demonstrated signal and a suitable separate calibration cohort exists.

## Study Library research paper lists

Use these lists for the method that the next experiment needs. The [library reading guide](../../notes/Study-Library/Research-Papers/README.md) describes the recommended reading order.

### Model Editing

- [01 ROME - Locating and Editing Factual Associations in GPT](../../notes/Study-Library/Research-Papers/1-Model-Editing/01%20ROME%20-%20Locating%20and%20Editing%20Factual%20Associations%20in%20GPT.pdf)
- [02 MEMIT - Mass-Editing Memory in a Transformer](../../notes/Study-Library/Research-Papers/1-Model-Editing/02%20MEMIT%20-%20Mass-Editing%20Memory%20in%20a%20Transformer.pdf)
- [03 Rewriting a Deep Generative Model](../../notes/Study-Library/Research-Papers/1-Model-Editing/03%20Rewriting%20a%20Deep%20Generative%20Model.pdf)
- [04 Editing a Classifier by Rewriting Its Prediction Rules](../../notes/Study-Library/Research-Papers/1-Model-Editing/04%20Editing%20a%20Classifier%20by%20Rewriting%20Its%20Prediction%20Rules.pdf)
- [05 Knowledge Neurons in Pretrained Transformers](../../notes/Study-Library/Research-Papers/1-Model-Editing/05%20Knowledge%20Neurons%20in%20Pretrained%20Transformers.pdf)
- [06 MEND - Fast Model Editing at Scale](../../notes/Study-Library/Research-Papers/1-Model-Editing/06%20MEND%20-%20Fast%20Model%20Editing%20at%20Scale.pdf)

### Training Free Weight Methods

- [01 Editing Models with Task Arithmetic](../../notes/Study-Library/Research-Papers/2-Training-Free-Weight-Methods/01%20Editing%20Models%20with%20Task%20Arithmetic.pdf)
- [02 Model Soups - Averaging Weights Without Extra Training](../../notes/Study-Library/Research-Papers/2-Training-Free-Weight-Methods/02%20Model%20Soups%20-%20Averaging%20Weights%20Without%20Extra%20Training.pdf)
- [03 TIES-Merging - Resolving Interference When Merging Models](../../notes/Study-Library/Research-Papers/2-Training-Free-Weight-Methods/03%20TIES-Merging%20-%20Resolving%20Interference%20When%20Merging%20Models.pdf)
- [04 Git Re-Basin - Merging Models Modulo Permutation Symmetries](../../notes/Study-Library/Research-Papers/2-Training-Free-Weight-Methods/04%20Git%20Re-Basin%20-%20Merging%20Models%20Modulo%20Permutation%20Symmetries.pdf)
- [05 Language Models Can Rewrite Their Own Weights (project Paper A)](../../notes/Study-Library/Research-Papers/2-Training-Free-Weight-Methods/05%20Language%20Models%20Can%20Rewrite%20Their%20Own%20Weights%20%28project%20Paper%20A%29.pdf)
- [06 Counterfactual World Models - JEPAs (project Paper B)](../../notes/Study-Library/Research-Papers/2-Training-Free-Weight-Methods/06%20Counterfactual%20World%20Models%20-%20JEPAs%20%28project%20Paper%20B%29.pdf)

### Writing Programs Into Weights

- [01 Thinking Like Transformers (RASP)](../../notes/Study-Library/Research-Papers/3-Writing-Programs-Into-Weights/01%20Thinking%20Like%20Transformers%20%28RASP%29.pdf)
- [02 Tracr - Compiled Transformers as a Laboratory for Interpretability](../../notes/Study-Library/Research-Papers/3-Writing-Programs-Into-Weights/02%20Tracr%20-%20Compiled%20Transformers%20as%20a%20Laboratory%20for%20Interpretability.pdf)

### Vision Units and Circuits

- [01 Visualizing and Understanding Convolutional Networks](../../notes/Study-Library/Research-Papers/4-Vision-Units-and-Circuits/01%20Visualizing%20and%20Understanding%20Convolutional%20Networks.pdf)
- [02 Network Dissection](../../notes/Study-Library/Research-Papers/4-Vision-Units-and-Circuits/02%20Network%20Dissection.pdf)
- [03 GAN Dissection](../../notes/Study-Library/Research-Papers/4-Vision-Units-and-Circuits/03%20GAN%20Dissection.pdf)
- [04 Understanding the Role of Individual Units in a Deep Network](../../notes/Study-Library/Research-Papers/4-Vision-Units-and-Circuits/04%20Understanding%20the%20Role%20of%20Individual%20Units%20in%20a%20Deep%20Network.pdf)
- [05 Grad-CAM](../../notes/Study-Library/Research-Papers/4-Vision-Units-and-Circuits/05%20Grad-CAM.pdf)
- [06 Linear Classifier Probes](../../notes/Study-Library/Research-Papers/4-Vision-Units-and-Circuits/06%20Linear%20Classifier%20Probes.pdf)

### Causal Interventions and Patching

- [01 Causal Mediation Analysis for Neural NLP](../../notes/Study-Library/Research-Papers/5-Causal-Interventions-and-Patching/01%20Causal%20Mediation%20Analysis%20for%20Neural%20NLP.pdf)
- [02 Interpretability in the Wild - IOI Circuit](../../notes/Study-Library/Research-Papers/5-Causal-Interventions-and-Patching/02%20Interpretability%20in%20the%20Wild%20-%20IOI%20Circuit.pdf)
- [03 ACDC - Towards Automated Circuit Discovery](../../notes/Study-Library/Research-Papers/5-Causal-Interventions-and-Patching/03%20ACDC%20-%20Towards%20Automated%20Circuit%20Discovery.pdf)
- [04 Towards Best Practices of Activation Patching](../../notes/Study-Library/Research-Papers/5-Causal-Interventions-and-Patching/04%20Towards%20Best%20Practices%20of%20Activation%20Patching.pdf)
- [05 How to Use and Interpret Activation Patching](../../notes/Study-Library/Research-Papers/5-Causal-Interventions-and-Patching/05%20How%20to%20Use%20and%20Interpret%20Activation%20Patching.pdf)

### Features Superposition Steering

- [01 Toy Models of Superposition](../../notes/Study-Library/Research-Papers/6-Features-Superposition-Steering/01%20Toy%20Models%20of%20Superposition.pdf)
- [02 Sparse Autoencoders Find Highly Interpretable Features](../../notes/Study-Library/Research-Papers/6-Features-Superposition-Steering/02%20Sparse%20Autoencoders%20Find%20Highly%20Interpretable%20Features.pdf)
- [03 Activation Addition - Steering Without Optimization](../../notes/Study-Library/Research-Papers/6-Features-Superposition-Steering/03%20Activation%20Addition%20-%20Steering%20Without%20Optimization.pdf)
- [04 Representation Engineering](../../notes/Study-Library/Research-Papers/6-Features-Superposition-Steering/04%20Representation%20Engineering.pdf)
- [05 Open Problems in Mechanistic Interpretability](../../notes/Study-Library/Research-Papers/6-Features-Superposition-Steering/05%20Open%20Problems%20in%20Mechanistic%20Interpretability.pdf)

### Detector architecture papers

- [1 ResNet - Deep Residual Learning](../../notes/Study-Library/CV-Papers/1%20ResNet%20-%20Deep%20Residual%20Learning.pdf)
- [2 MobileNetV1 - Depthwise Separable Convolutions](../../notes/Study-Library/CV-Papers/2%20MobileNetV1%20-%20Depthwise%20Separable%20Convolutions.pdf)
- [3 MobileNetV2 - Inverted Residuals, ReLU6, SSDLite](../../notes/Study-Library/CV-Papers/3%20MobileNetV2%20-%20Inverted%20Residuals%2C%20ReLU6%2C%20SSDLite.pdf)
- [4 MobileNetV3 - Hardswish, Your Backbone](../../notes/Study-Library/CV-Papers/4%20MobileNetV3%20-%20Hardswish%2C%20Your%20Backbone.pdf)
- [5 SSD - Single Shot MultiBox Detector](../../notes/Study-Library/CV-Papers/5%20SSD%20-%20Single%20Shot%20MultiBox%20Detector.pdf)

## Foundation PDFs

Use these for background on estimation, validation, filters, training, and the detector's architectural components.

### Books

- [01-Statistical-Learning-with-Python](../../notes/Study-Library/PDF%20originals/01-Statistical-Learning-with-Python.pdf)
- [02-Dive-into-Deep-Learning](../../notes/Study-Library/PDF%20originals/02-Dive-into-Deep-Learning.pdf)
- [03-Kalman-and-Bayesian-Filters-in-Python](../../notes/Study-Library/PDF%20originals/03-Kalman-and-Bayesian-Filters-in-Python.pdf)
- [04-Reinforcement-Learning-An-Introduction](../../notes/Study-Library/PDF%20originals/04-Reinforcement-Learning-An-Introduction.pdf)

### Computer vision lecture notes

- [01 Python and NumPy Tutorial](../../notes/Study-Library/CS231n-Notes/01%20Python%20and%20NumPy%20Tutorial.pdf)
- [02 Image Classification and Data Splits](../../notes/Study-Library/CS231n-Notes/02%20Image%20Classification%20and%20Data%20Splits.pdf)
- [03 Linear Classification](../../notes/Study-Library/CS231n-Notes/03%20Linear%20Classification.pdf)
- [04 Optimization and Gradient Descent](../../notes/Study-Library/CS231n-Notes/04%20Optimization%20and%20Gradient%20Descent.pdf)
- [05 Backpropagation](../../notes/Study-Library/CS231n-Notes/05%20Backpropagation.pdf)
- [06 Neural Networks 1 - Neurons and Activations](../../notes/Study-Library/CS231n-Notes/06%20Neural%20Networks%201%20-%20Neurons%20and%20Activations.pdf)
- [07 Neural Networks 2 - Data, BatchNorm, Losses](../../notes/Study-Library/CS231n-Notes/07%20Neural%20Networks%202%20-%20Data%2C%20BatchNorm%2C%20Losses.pdf)
- [08 Neural Networks 3 - Training and Tuning](../../notes/Study-Library/CS231n-Notes/08%20Neural%20Networks%203%20-%20Training%20and%20Tuning.pdf)
- [09 Case Study - A Tiny Network End to End](../../notes/Study-Library/CS231n-Notes/09%20Case%20Study%20-%20A%20Tiny%20Network%20End%20to%20End.pdf)
- [10 Convolutional Networks and Backbones](../../notes/Study-Library/CS231n-Notes/10%20Convolutional%20Networks%20and%20Backbones.pdf)
- [11 Visualizing What CNNs Learn](../../notes/Study-Library/CS231n-Notes/11%20Visualizing%20What%20CNNs%20Learn.pdf)
- [12 Transfer Learning](../../notes/Study-Library/CS231n-Notes/12%20Transfer%20Learning.pdf)

### Study guide

- [D2L Study Guide](../../notes/Study-Library/D2L%20Study%20Guide.pdf)

## Aryan's mechanistic interpretability collection

Sixteen unique PDFs from `mech_interp_papers.zip`. Start with the circuit papers for interventions on the existing detector. Use the physics and representation papers to formulate tests for scale or context effects.

### Circuit discovery and verification

- **[Queued]** [Conmy et al., Automated Circuit Discovery](mech_interp/Conmy_2023_ACDC_Automated_Circuit_Discovery.pdf). Adapt the edge-pruning idea to a small graph of existing detector taps. Test whether a reduced graph reproduces a specific signed offset response on separate images. Compare it with equally sized random graphs and check that restoring removed edges recovers the response.
- **[Queued]** [Wang et al., Indirect Object Identification](mech_interp/Wang_2022_IOI_Circuit_GPT2.pdf). Read for how to test whether components are needed for a behavior and whether the proposed circuit is sufficient to reproduce it.
- [Rai et al., Practical Review](mech_interp/Rai_2025_Practical_Review_MechInterp.pdf), [Sharkey et al., Open Problems](mech_interp/Sharkey_2025_Open_Problems_MechInterp.pdf), [Mechanistic Interpretability of Deep Neural Networks](mech_interp/Causal_Interventions_Robustness_Pruning_2026.pdf), and [Sawant, Circuits, Sparse Features and Symbolic Reasoning](mech_interp/Sawant_2026_Circuits_Sparse_Features_Symbolic.pdf). Background for comparing intervention methods and judging the scope of a circuit claim.

### Representation and training

- [Elhage et al., Toy Models of Superposition](mech_interp/Elhage_2022_Toy_Models_Superposition.pdf) and [Cunningham et al., Sparse Autoencoders](mech_interp/Cunningham_2023_Sparse_Autoencoders.pdf). Use if single-channel effects change with context. Compare directions in the same activation space and verify them by intervention.
- [Nanda et al., Progress Measures for Grokking](mech_interp/Nanda_2023_Progress_Measures_Grokking.pdf), [Hoogland et al., Loss Landscape Degeneracy](mech_interp/Hoogland_2025_Loss_Landscape_Degeneracy_SLT.pdf), and [Shwartz-Ziv and Tishby, Information Bottleneck](mech_interp/ShwartzZiv_Tishby_2017_Information_Bottleneck.pdf). Background for questions about how representations develop during training.

### Physics and scale

- **[Queued]** [Mehta and Schwab, Variational Renormalization Group](mech_interp/Mehta_Schwab_2014_Variational_RG_Deep_Learning.pdf) and [Gong and Xia, Renormalization Group Correspondence](mech_interp/Gong_Xia_2022_Rigorous_RG_Deep_Learning.pdf). Motivate testing which controlled image structures survive downsampling and which depend on the sampling grid. Establish the correspondence experimentally for the detector.
- [Bahri et al., Statistical Mechanics of Deep Learning](mech_interp/Bahri_2020_StatMech_Deep_Learning.pdf) and [Poole et al., Transient Chaos](mech_interp/Poole_2016_Transient_Chaos.pdf). Background for measuring layerwise amplification or loss of a controlled perturbation.
- [Patil et al., PhysSAE](mech_interp/Patil_2026_PhysSAE_PINNs.pdf). A sparse-feature study in physics-informed neural networks. Useful as a comparison when the underlying physical quantity is known.
