# Frozen predictions for the new grid (v1)

Saved 2026-12-01T09:13:34Z before any detector run on these conditions. Record: `research/audit/b9_flip_predictor/frozen__v1.json` (sha256 2db74c37c8faa2ff3c8163c36789ca6d2c4b6745bb9a00cb69cba08c4d5b5c9e). Development: `research/audit/b9_flip_predictor/development__v3.json`.

Condition-mean predictions of input 53's interaction, image-weighted over the 46 validation images. Cell-level `+offset` predictions add the per-cell offsets saved in the JSON.

## Block 9 reset interaction

Ridge strength: params λ 10.0, pixels λ 1000.0.

| Condition | angle | phase | constant | params | pixels |
|---|---:|---:|---:|---:|---:|
| a22 | 22.5 | 0 | +0.129 | +0.106 | +0.128 |
| a67 | 67.5 | 0 | +0.129 | -0.003 | +0.127 |
| a90 | 90 | 0 | +0.129 | -0.009 | +0.126 |
| a112 | 112.5 | 0 | +0.129 | +0.029 | +0.127 |
| a157 | 157.5 | 0 | +0.129 | +0.138 | +0.128 |
| ph45 | 0 | 45 | +0.129 | +0.166 | +0.129 |
| ph270 | 0 | 270 | +0.129 | +0.123 | +0.128 |
| a45ph180 | 45 | 180 | +0.129 | +0.058 | +0.127 |
| a135ph180 | 135 | 180 | +0.129 | +0.103 | +0.128 |

## Block 9 minus block 8

Ridge strength: params λ 1000.0, pixels λ 10.0.

| Condition | angle | phase | constant | params | pixels |
|---|---:|---:|---:|---:|---:|
| a22 | 22.5 | 0 | +0.566 | +0.566 | +0.533 |
| a67 | 67.5 | 0 | +0.566 | +0.564 | +0.469 |
| a90 | 90 | 0 | +0.566 | +0.563 | +0.423 |
| a112 | 112.5 | 0 | +0.566 | +0.564 | +0.475 |
| a157 | 157.5 | 0 | +0.566 | +0.566 | +0.539 |
| ph45 | 0 | 45 | +0.566 | +0.567 | +0.593 |
| ph270 | 0 | 270 | +0.566 | +0.566 | +0.576 |
| a45ph180 | 45 | 180 | +0.566 | +0.565 | +0.493 |
| a135ph180 | 135 | 180 | +0.566 | +0.565 | +0.508 |
