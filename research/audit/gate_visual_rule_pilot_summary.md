# Channel 229 gate, visual cue: pilot

Discovery: 20000 cells (7411 active), 7151 matched pairs.
Test: 20000 cells (6510 active), 6261 matched pairs.

Discovery cue statistics (AUC with tied scores at average rank; pairs = active cell vs nearest inactive neighbour):

| cue | AUC | pairs wins | ties | losses | win rate |
|---|---|---|---|---|---|
| fg | 0.407 | 811 | 4969 | 1371 | 0.113 |
| vert | 0.493 | 3612 | 36 | 3503 | 0.505 |
| horiz | 0.519 | 3647 | 30 | 3474 | 0.510 |
| vert_ratio | 0.462 | 3554 | 36 | 3561 | 0.497 |
| contrast | 0.507 | 3578 | 36 | 3537 | 0.500 |

Proposed rule (discovery only): gate opens when fg <= 0.8125 (discovery balanced accuracy 0.582).

Test set, frozen rule:
- AUC of the cue alone: 0.425
- balanced accuracy, rule: 0.567
- balanced accuracy, constant all-active: 0.500; constant all-inactive: 0.500 (baseline 0.5)
- matched pairs: 652 wins, 4447 ties, 1162 losses (win rate 0.104)

Test pairs by image (wins / ties / losses):
- image 577735: 1 / 41 / 9
- image 376206: 4 / 97 / 4
- image 391140: 31 / 121 / 19
- image 52017: 50 / 121 / 33
- image 85478: 1 / 73 / 2
- image 455448: 20 / 46 / 20
- image 551780: 3 / 38 / 0
- image 128051: 33 / 123 / 26
- image 42563: 1 / 166 / 3
- image 190007: 1 / 134 / 4
- image 571718: 34 / 24 / 52
- image 572956: 3 / 19 / 28
- image 370478: 9 / 65 / 23
- image 409630: 12 / 51 / 22
- image 110042: 17 / 110 / 18
- image 456662: 15 / 100 / 31
- image 153510: 5 / 65 / 10
- image 222825: 12 / 114 / 24
- image 42070: 23 / 117 / 14
- image 802: 7 / 117 / 12
- image 323895: 14 / 98 / 13
- image 581357: 27 / 133 / 42
- image 409867: 1 / 109 / 2
- image 112634: 19 / 83 / 46
- image 229221: 6 / 87 / 12
- image 394559: 11 / 137 / 33
- image 235778: 6 / 33 / 8
- image 187144: 47 / 154 / 22
- image 521405: 10 / 30 / 17
- image 106389: 7 / 56 / 25
- image 292236: 23 / 48 / 97
- image 268375: 19 / 71 / 33
- image 217425: 3 / 42 / 2
- image 356169: 0 / 172 / 16
- image 500477: 0 / 4 / 32
- image 183127: 2 / 81 / 6
- image 537270: 21 / 19 / 39
- image 322959: 24 / 91 / 24
- image 569917: 7 / 128 / 18
- image 451155: 8 / 102 / 11
- image 475678: 1 / 17 / 13
- image 162035: 6 / 18 / 8
- image 519039: 5 / 157 / 16
- image 119038: 2 / 181 / 40
- image 559543: 10 / 128 / 36
- image 384666: 17 / 93 / 41
- image 210230: 26 / 50 / 28
- image 55950: 19 / 136 / 73
- image 517069: 15 / 98 / 18
- image 226154: 14 / 149 / 37

Auc self-check: {"all_tied_example_auc": 0.5, "separable_example_auc": 1.0}

