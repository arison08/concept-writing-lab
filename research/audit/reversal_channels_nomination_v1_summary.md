# Reversal channels: discovery nomination (v1)

67 reversal pairs in 24 images {'S+M-': 21, 'S-M+': 46}. Shares sum to 1 within 1.6e-05.

**Frozen list L: [621, 255, 554, 596, 135]**. Frozen magnitude control C: [653, 484, 65, 331, 402].

Concentration: median 1.0 channels reach 50% of R and 2.0 reach 80% (0 pairs never reach 80% using only aligned channels). Image top-10 Jaccard mean 0.285 vs random 0.008.

| channel | score (mean share) | consistency | mean abs contrib, all pairs |
|---:|---:|---:|---:|
| 621 | +0.2830 | 0.83 | 0.2458 |
| 255 | +0.2647 | 0.62 | 0.2034 |
| 554 | +0.1717 | 0.83 | 0.1541 |
| 596 | +0.0871 | 0.71 | 0.1384 |
| 135 | +0.0737 | 0.71 | 0.0692 |
| 626 | +0.0674 | 0.50 | 0.0334 |
| 290 | +0.0595 | 0.71 | 0.0400 |
| 65 | +0.0502 | 0.67 | 0.0757 |
| 473 | +0.0403 | 0.92 | 0.0393 |
| 101 | +0.0313 | 0.75 | 0.0315 |
| 158 | +0.0293 | 0.75 | 0.0249 |
| 331 | +0.0210 | 0.42 | 0.0696 |
| 186 | +0.0207 | 0.71 | 0.0348 |
| 6 | +0.0202 | 0.71 | 0.0106 |
| 575 | +0.0157 | 0.58 | 0.0386 |

In-sample (biased): E_L 0.880 [0.740, 1.022], E_C -0.113, oracle top-5 1.472, by type {'S-M+': {'pairs': 46, 'images': 21, 'E_L': 0.9642291240842176}, 'S+M-': {'pairs': 21, 'images': 12, 'E_L': 0.47729065615989735}}, aligned list contribution {'reversal': 0.7323131783681992, 'non_reversal_nonzero_S': 0.8680091128213825}.
Leave-one-reversal-image-out: E_L 0.880, E_C -0.113, oracle 1.472; empty-list folds 0; channel frequency in fold lists {621: 24, 255: 24, 554: 24, 596: 24, 135: 24}.

Discovery only. These numbers nominate and do not test.
