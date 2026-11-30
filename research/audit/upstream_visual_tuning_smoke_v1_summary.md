# Upstream visual tuning (smoke_v1)

16 synthetic grayscale stimuli. No COCO images loaded.
At one interior grid cell, select the largest mean 3×3 activation increase on four discovery phases.
Compare with its orthogonal orientation at matched period and RMS contrast on four interleaved phases.
The phase check varies phase only. The result has no natural-image or other-location validation.
Gray baseline [229 pre-ReLU6, 229 width contribution, total width] = [-0.27437877655029297, 0.0, -7.681958198547363].

| Input | Stripe normal | Period | RMS contrast | Phase-check activation (preferred / orthogonal) |
|---|---|---:|---:|---:|
| 53 | 90° vs 0° | 16 px | 0.12 | +0.4401 / -0.3269 |
| 72 | 0° vs 90° | 16 px | 0.12 | +0.7139 / +0.2915 |

## Single-channel patch into gray baseline, phase check

| Input and condition | Δ pre-ReLU6 | Δ width via 229 | Δ full width |
|---|---:|---:|---:|
| 53, preferred | +0.30796 | +0.03911 | -1.54639 |
| 53, orthogonal | -0.22499 | +0.00000 | +1.25330 |
| 72, preferred | -0.42649 | +0.00000 | +3.32193 |
| 72, orthogonal | -0.17551 | +0.00000 | +1.34377 |
