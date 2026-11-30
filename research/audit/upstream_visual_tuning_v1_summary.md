# Upstream visual tuning (v1)

768 synthetic grayscale stimuli. No COCO images loaded.
At one interior grid cell, select the largest mean 3×3 activation increase on four discovery phases.
Compare with its orthogonal orientation at matched period and RMS contrast on four interleaved phases.
The phase check varies phase only. The result has no natural-image or other-location validation.
Gray baseline [229 pre-ReLU6, 229 width contribution, total width] = [-0.27437877655029297, 0.0, -7.681958198547363].

| Input | Stripe normal | Period | RMS contrast | Phase-check activation (preferred / orthogonal) |
|---|---|---:|---:|---:|
| 53 | 90° vs 0° | 32 px | 0.24 | +0.4990 / -0.3016 |
| 72 | 0° vs 90° | 32 px | 0.24 | +0.3581 / +0.2097 |

## Single-channel patch into gray baseline, phase check

| Input and condition | Δ pre-ReLU6 | Δ width via 229 | Δ full width |
|---|---:|---:|---:|
| 53, preferred | +0.35024 | +0.08835 | -1.69875 |
| 53, orthogonal | -0.20613 | +0.00000 | +1.16637 |
| 72, preferred | -0.21498 | +0.00000 | +1.65263 |
| 72, orthogonal | -0.12650 | +0.00000 | +0.96746 |
