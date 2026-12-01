# Input 72 new-image test: detector smoke

Two already-used discovery images [2431, 3255]. Pixel gate rerun with the frozen rule, then the reused input-72 swap and 672-channel accounting. Nothing here is a result about new images.

- Pixel gate: 16/16 cells accepted; measured 16; the accepted set equals the saved width-channel smoke's cells: True.
- Stimulus regeneration: channel vectors and widths vs `headroom_width_channels__smoke_v1`, max |Δ| 0.0. The reused `pixels()` also asserts every pixel statistic, and `cell_test()` compares widths with the saved width-route smoke readouts.
- Gain provenance: control gains vs the saved fine-trace control gains 0.0; natural vs shuffle batch control gains 0.0; applied gains equal the clamp in every forward (asserted); control and centre arms identical across textures 0.0.
- Patch geometry: window positions [9] (input 72 only, 3×3); outside the window changed by 0.0; inside vs donor 0.0.
- Width reconstruction (672-channel sum vs measured change): max 1.05e-06, bar 1e-5.
- The frozen scorer ran on these 16 cells; parity with the saved scorer is checked separately on all 333 saved cells (`parity`).
- **PASSED** in 15.0 s.
