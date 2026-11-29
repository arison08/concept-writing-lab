# Patch decomposition of channel 229, discovery pairs: smoke

Verification: recomputed pre-activation vs logged pre, max abs error 2.33e-06 over 88 cells.
Folded kernel sum K = +25.4919; folded bias b = +1.2323 (cancels in differences).
Discovery pairs: 21.

## Overall (active minus inactive)

- mean difference in pre: +1.4176
- term1 (patch mean x K): +0.9273 (share 0.6541515487427664; sign matches total in 0.9523809523809523)
- term2 (kernel-weighted deviation): +0.4903 (share 0.3458486067400559; sign matches total in 0.7142857142857143)

## By image

| image | pairs | mean diff pre | mean term1 | mean term2 | term1 sign match | term2 sign match |
|---|---|---|---|---|---|---|
| 136355 | 21 | +1.418 | +0.927 | +0.490 | 0.95 | 0.71 |

Counterexample pairs (term1 or term2 opposes the total difference): 3.
Crops and contribution maps: /home/aryan/Repos/wsp-replication/research/audit/patch_decomposition_crops/smoke.
