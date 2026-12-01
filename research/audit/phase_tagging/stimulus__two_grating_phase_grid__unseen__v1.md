# Stimulus checks: `two_grating_phase_grid`, unseen phases

**Overall:** pass. Spatial FFT = over pixels of one rendered image (checks the stimulus). The detector's phase response is analysed separately, by a DFT over the phase settings.

## Rendered fields (no photo)

| pair, contrast | points | phase error A / B alone (rad) | in the joint image | carrier |F| range A / B | joint power range | taper cross term | pixel four-arm |
|---|---:|---|---|---|---:|---:|---:|
| sf, 0.06 | 25 | 2.2e-04 / 2.0e-05 | 2.8e-03 / 2.6e-03 | 0.0050 / 0.0049 | 0.0021 | 0.0010 | 6.0e-08 |
| sf, 0.12 | 25 | 2.2e-04 / 2.0e-05 | 2.8e-03 / 2.6e-03 | 0.0050 / 0.0049 | 0.0021 | 0.0010 | 6.0e-08 |
| ori, 0.06 | 25 | 2.2e-04 / 2.2e-04 | 2.2e-03 / 2.2e-03 | 0.0042 / 0.0042 | 0.0008 | 0.0004 | 6.0e-08 |
| ori, 0.12 | 25 | 2.2e-04 / 2.2e-04 | 2.2e-03 / 2.2e-03 | 0.0042 / 0.0042 | 0.0008 | 0.0004 | 6.0e-08 |

## On photos (46 images, 4 cells, 18400 conditions)

| quantity | unclipped conditions | clipped conditions |
|---|---:|---:|
| count | 18400 | 0 |
| max clipped fraction | – | 0.0000 |
| pixel four-arm max abs | 8.9e-08 | – |
| after model.transform | 1.8e-07 | – |
| four-arm residual at f_A ± f_B (/ carrier A) | 1.2e-07 | – |

model.transform versus (x − 0.5) / 0.5: 0.0 (no resampling shift).

## Stride lattice

Aperture centre at pixel coordinate 16r + 7.5 (between pixels). The engine never translates the aperture, so a phase setting shifts only the carrier inside a fixed window. A linear stage can move energy by aliasing without producing any four-arm interaction.

| tap | stride (px) | aperture-centre offset (px) | same for all cells |
|---|---:|---|---|
| input | 1 | [[0.5, 0.5]] | True |
| stem_bn | 2 | [[1.5, 1.5]] | True |
| b0 | 2 | [[1.5, 1.5]] | True |
| b1 | 2 | [[1.5, 1.5]] | True |
| b2 | 4 | [[3.5, 3.5]] | True |
| b3 | 4 | [[3.5, 3.5]] | True |
| b4 | 8 | [[7.5, 7.5]] | True |
| b5 | 8 | [[7.5, 7.5]] | True |
| b6 | 8 | [[7.5, 7.5]] | True |
| b7 | 16 | [[7.5, 7.5]] | True |
| b8 | 16 | [[7.5, 7.5]] | True |
| b9 | 16 | [[7.5, 7.5]] | True |
| b10 | 16 | [[7.5, 7.5]] | True |
| b11 | 16 | [[7.5, 7.5]] | True |
| b12 | 16 | [[7.5, 7.5]] | True |
| proj_bn | 16 | [[7.5, 7.5]] | True |

**sf**: frequencies (cycles/px, (fy, fx)) A (0.03125, 0.0); B (0.0625, 0.0); A+B (0.09375, 0.0); A-B (-0.03125, 0.0)

| tap | A | B | A + B | A − B |
|---|---|---|---|---|
| input (stride 1) | below Nyquist | below Nyquist | below Nyquist | below Nyquist |
| stem_bn (stride 2) | below Nyquist | below Nyquist | below Nyquist | below Nyquist |
| b2 (stride 4) | below Nyquist | below Nyquist | below Nyquist | below Nyquist |
| b4 (stride 8) | below Nyquist | at Nyquist | aliased | below Nyquist |
| b7 (stride 16) | at Nyquist | folds to DC | aliased | at Nyquist |

- A: 5 settings; each step shifts the carrier 6.40 px = 0.40 of the stride-16 lattice.
- B: 5 settings; each step shifts the carrier 3.20 px = 0.20 of the stride-16 lattice.

**ori**: frequencies (cycles/px, (fy, fx)) A (0.03125, 0.0); B (0.0, 0.03125); A+B (0.03125, 0.03125); A-B (0.03125, -0.03125)

| tap | A | B | A + B | A − B |
|---|---|---|---|---|
| input (stride 1) | below Nyquist | below Nyquist | below Nyquist | below Nyquist |
| stem_bn (stride 2) | below Nyquist | below Nyquist | below Nyquist | below Nyquist |
| b2 (stride 4) | below Nyquist | below Nyquist | below Nyquist | below Nyquist |
| b4 (stride 8) | below Nyquist | below Nyquist | below Nyquist | below Nyquist |
| b7 (stride 16) | at Nyquist | at Nyquist | at Nyquist | at Nyquist |

- A: 5 settings; each step shifts the carrier 6.40 px = 0.40 of the stride-16 lattice.
- B: 5 settings; each step shifts the carrier 6.40 px = 0.40 of the stride-16 lattice.
