# Far-background cues for channel 229: pilot

Scope: far background (d <= -24 px, no annotated mask in the 16 px window). Cells: 18085 in 92 images.
Split (seed 0): discovery 46 images, validation 46 images.
Tolerances: |object distance diff| <= 8 px, |border diff| <= 16 px, grid <= 4 cells.
Pairs: discovery 1762 (from 46 images; 2105 active cells unmatched); validation 1883 (from 46 images; 1706 unmatched).

## Discovery: active minus inactive, per cue

| cue | pairs | wins | ties | losses | balance | mean diff |
|---|---|---|---|---|---|---|
| contrast | 1762 | 931 | 5 | 826 | +0.06 | 0.0033 |
| edge | 1762 | 864 | 4 | 894 | -0.02 | -0.0005 |
| brightness | 1762 | 902 | 5 | 855 | +0.03 | 0.0077 |
| saturation | 1762 | 923 | 39 | 800 | +0.07 | 0.0047 |

No cue met the bar on discovery (>= 20 pairs and |balance| >= 0.2). Result: too weak to pursue; validation not scored.

Crops: /home/aryan/Repos/wsp-replication/research/audit/far_background_crops/pilot (16 px window x4 and 64 px context; red marker at the cell centre; red mask edge in context).
