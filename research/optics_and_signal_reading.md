# Optics and signal processing for detector experiments

## 1. Nonlinear system identification

Schoukens, Vaes and Pintelon separate linear response and nonlinear distortion with designed multisine inputs. Our adaptation is to sweep the two grating phases independently and transform the output over the phase coordinates. A spatial FFT of the image checks the stimulus. A separate FFT over the phase sweep measures how the detector responds as phases vary. [Paper](https://arxiv.org/abs/1804.09587)

**Experiment.** Form the four-arm interaction I = R(A+B) − R(A) − R(B) + R(0). Use distinct carrier frequencies or orientations, shared headroom, the same taper, and check the actual tensor identity A+B−A−B+0 after preprocessing. Verify the affine tap is at the numerical floor. Measure mixed phase harmonics at pre- and post-activation taps. Repeat across two amplitudes and several baseline contexts before naming a mechanism. Freeze a prediction for held-out phase pairs from the isolated responses and the actual activation rule. The FFT describes the phase interactions. To identify where they arise, use the tap and the weight-based prediction.

**Toy calculation verified.** With scalar pushes a = 0.6 cos(φ), b = 0.5 cos(ψ), and baseline z = −0.15, all four Hardswish inputs lie in its quadratic region. The predicted interaction is ab/3. A 32×32 phase sweep agrees to within 1e−14. The affine control has no measurable interaction. In the normalized phase FFT the four mixed coefficients at (±1, ±1) have magnitude 0.025. At the same baseline a ReLU produces additional components when a push crosses zero. Its RMS outside those four coefficients is 0.0999 in this toy. This is a scalar engineering check.

## 2. Spatial filtering and phase versus energy

MIT's Fourier-optics lecture covers spatial filtering and transfer functions. Adelson and Bergen provide a concrete energy baseline by combining squared quadrature filter outputs. Movshon and colleagues demonstrate how to probe spatial summation with gratings. In the detector, compare signed sine and cosine responses with the corresponding energy baseline under matched rendered conditions. A useful prediction is a gate opening at one phase arrangement and staying closed at another. [MIT lecture](https://ocw.mit.edu/courses/2-71-optics-spring-2009/resources/lecture-18-spatial-filtering-lens-transfer-functions-transforms/) · [Adelson and Bergen](https://www.cns.nyu.edu/~tony/vns/readings/adelson-bergen-1985.pdf) · [Movshon et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC1282765/)

## 3. Sampling and aliasing

Zhang tests how downsampling contributes to shift sensitivity in convolutional networks. For SSDLite, keep the anchor fixed and separate changes to grating phase from moving the whole stimulus across the stride lattice. Compare taps immediately before and after a strided operation, with a low-frequency control. For a spatial FFT on a feature map, express frequencies in the original pixel coordinates and account for folding at each stride. Aliasing can move spectral energy without producing a four-arm interaction if the full operation is linear. [ICML paper](https://proceedings.mlr.press/v97/zhang19a.html)

## 4. Optical transmission matrices

Popoff and colleagues measured an optical input–output matrix to control light passing through a scattering medium. Our parallel is the detector Jacobian at a particular recipient state. Compare the singular directions of the map from input-53 and input-72 edits to four decoded box coordinates and a class margin. Use explicit output units and a shared perturbation budget, then check designed edits against the exact computation. Repeat across recipients and amplitudes to test how far a single local matrix applies. [Physical Review Letters paper](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.104.100601)

## 5. Fast Fourier transform

Cooley and Tukey's paper supplies the efficient transform. It is useful for checking rendered power, measuring spatial spectra and extracting phase interaction coefficients. The experimental controls determine what those coefficients mean. [Original paper](https://www.ams.org/mcom/1965-19-090/S0025-5718-1965-0178586-1/S0025-5718-1965-0178586-1.pdf)

## 6. Visual neuroscience and frequency tagging

Norcia and colleagues used separately tagged visual stimuli to measure lateral interaction, and reported that suppression and intermodulation could have different orientation tuning. Their experiment uses temporal tags in human visual responses. In SSDLite the corresponding independent variables are the two spatial grating phases, sampled across static images. Compare the mean surround effect with mixed-phase energy at each tap. A similar mean alongside different mixed components is a candidate explanation for the apparent agreement of intact readouts and disagreement under boundary resets. [Primary experiment](https://pmc.ncbi.nlm.nih.gov/articles/PMC6740422/)

## 7. Active subspaces in engineering

Constantine, Dow and Wang use gradients measured across inputs to find a common low-dimensional subspace. The detector analogue is an eigendecomposition of the image-weighted average of JᵀJ, where J maps candidate edits to normalized decoded box coordinates and, if included, a separately scaled class margin. This differs from decomposing an individual recipient matrix. Learn the directions on tuning images, then compare a common basis with random equal-size bases and recipient-specific directions at the same edit budget. Score exact head responses and useful correction, alongside the fraction of squared sensitivity preserved. A direction that preserves variance can still miss the corrections objects need. [SIAM paper](https://epubs.siam.org/doi/10.1137/130916138)

## 8. Discovering compact equations

Brunton, Proctor and Kutz select sparse terms from a library of candidates when identifying dynamical equations. The detector adaptation is a static response-model test. Specify a short library of signed isolated responses, products, gate crossings and main-effect energies. Fit on discovery contexts and test on unseen phase pairs and recipient images. Compare against the known filter-and-activation composition and a power-only model. A surviving term is a candidate for a scoped intervention test. [SINDy paper](https://arxiv.org/abs/1509.03580)
