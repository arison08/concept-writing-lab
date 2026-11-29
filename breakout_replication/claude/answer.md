# Hand-written policy network for MinAtar Breakout

## Strategy

Between paddle hits, the ball's horizontal motion is a simple folded line. It moves one column per step and reflects at the side walls with a doubled wall cell (…8, 9, 9, 8…). Bricks and the ceiling flip only the vertical direction. The paddle moves at the same speed, so it can shadow the ball exactly. The policy has three modes.

1. **Descending ball below the bricks** (ball row ≥ 3, trail one row up). The network predicts the catch window: the column where the ball will be on row 8, and the column one step later. The paddle moves to the nearest cell of that window and then waits with no-op. Waiting avoids action changes, so sticky actions rarely hurt. If an overshoot happens, it lands in the other window cell.
   - The window is computed in "unfolded" coordinates: m = x + D·(8.5 − y), where D is the horizontal heading.
   - Ball and trail are one-hot and adjacent, so m splits into a ball-cell table plus a trail-cell table:
     - ball weight: x + f(x)(8.5 − y)
     - trail weight: −g(x_t)(7.5 − y_t)
     - f = [0,0,2,2,4,4,6,6,8,8] and g = [−1,1,1,3,3,5,5,7,7,9]
   - With these tables, f(x_b) − g(x_t) gives the correct heading even at wall clamps and at the reset state.
   - Folding at the walls is done exactly with half-plane tests: right if (m−p>1 ∧ m+p<18) ∨ m+p<−2, and the mirror tests for left.
2. **Ball just bounced off the paddle** (ball and trail both on row 8). After a "reverse" catch, the trail points the wrong way. The correct move is always toward whichever of {ball column, trail column} the paddle is not on. The sign of x_b + x_t − 2p decides this, with ±0.5 corrections at the walls.
3. **All other states** (ascending, brick or ceiling bounces, high rows). The paddle tracks the ball's next column, x + D. Because speeds match, it stays aligned, and any lag is recovered at wall clamps.

## Hidden units

**Layer 1**

| Unit | Name | What it computes |
|---|---|---|
| h0 | Qm | 0.005·m, used as a nearly linear pass-through |
| h1 | Qp | 0.005·paddle column |
| h2 | Qs | 0.005·(x_b + D) |
| h3 | Qj | 0.005·(x_b + x_t + wall terms) |
| h4 | Dg | ±1 gate: descending and ball row ≥ 3 |
| h5 | Jg | ±1 gate: ball and trail both on row 8 |

**Layer 2** (each threshold has a margin of at least 0.5, gain 10)

| Units | Meaning |
|---|---|
| 0–5 | Gated window tests a1, n2, a3, b1, nb2, b3 |
| 6–7 | Tracking right/left, active only when neither gate is on |
| 8–9 | Just-bounced right/left |

**Logits**
- Right = 30·([a1] − [n2] + [a3] + [rt] + [jr]).
- Left = the mirror of right.
- No-op = 15; up, down and fire = −15.

```edits
# ================= LAYER 1 =================
# unit 0: Qm = 0.005 * m  (ball table + trail table)
W1[3:600:6, 0] = [0, 1, 19, 20, 38, 39, 57, 58, 76, 77,
  0, 1, 17, 18, 34, 35, 51, 52, 68, 69,
  0, 1, 15, 16, 30, 31, 45, 46, 60, 61,
  0, 1, 13, 14, 26, 27, 39, 40, 52, 53,
  0, 1, 11, 12, 22, 23, 33, 34, 44, 45,
  0, 1, 9, 10, 18, 19, 27, 28, 36, 37,
  0, 1, 7, 8, 14, 15, 21, 22, 28, 29,
  0, 1, 5, 6, 10, 11, 15, 16, 20, 21,
  0, 1, 3, 4, 6, 7, 9, 10, 12, 13,
  0, 1, 1, 2, 2, 3, 3, 4, 4, 5]
W1[4:600:6, 0] = [7.5, -7.5, -7.5, -22.5, -22.5, -37.5, -37.5, -52.5, -52.5, -67.5,
  6.5, -6.5, -6.5, -19.5, -19.5, -32.5, -32.5, -45.5, -45.5, -58.5,
  5.5, -5.5, -5.5, -16.5, -16.5, -27.5, -27.5, -38.5, -38.5, -49.5,
  4.5, -4.5, -4.5, -13.5, -13.5, -22.5, -22.5, -31.5, -31.5, -40.5,
  3.5, -3.5, -3.5, -10.5, -10.5, -17.5, -17.5, -24.5, -24.5, -31.5,
  2.5, -2.5, -2.5, -7.5, -7.5, -12.5, -12.5, -17.5, -17.5, -22.5,
  1.5, -1.5, -1.5, -4.5, -4.5, -7.5, -7.5, -10.5, -10.5, -13.5,
  0.5, -0.5, -0.5, -1.5, -1.5, -2.5, -2.5, -3.5, -3.5, -4.5,
  -0.5, 0.5, 0.5, 1.5, 1.5, 2.5, 2.5, 3.5, 3.5, 4.5,
  -1.5, 1.5, 1.5, 4.5, 4.5, 7.5, 7.5, 10.5, 10.5, 13.5]
W1[:, 0] *= 0.005
# unit 1: Qp = 0.005 * paddle column
W1[540:600:6, 1] = [0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045]
# unit 2: Qs = 0.005 * (ball_x + heading)   ball col: x+f(x), trail col: -g(x)
W1[9:600:60, 2] = 1
W1[15:600:60, 2] = 4
W1[21:600:60, 2] = 5
W1[27:600:60, 2] = 8
W1[33:600:60, 2] = 9
W1[39:600:60, 2] = 12
W1[45:600:60, 2] = 13
W1[51:600:60, 2] = 16
W1[57:600:60, 2] = 17
W1[4:600:60, 2] = 1
W1[10:600:60, 2] = -1
W1[16:600:60, 2] = -1
W1[22:600:60, 2] = -3
W1[28:600:60, 2] = -3
W1[34:600:60, 2] = -5
W1[40:600:60, 2] = -5
W1[46:600:60, 2] = -7
W1[52:600:60, 2] = -7
W1[58:600:60, 2] = -9
W1[:, 2] *= 0.005
# unit 3: Qj = 0.005 * (x_b + x_t + wall terms)
W1[3:600:60, 3] = 0.5
W1[9:600:60, 3] = 1
W1[15:600:60, 3] = 2
W1[21:600:60, 3] = 3
W1[27:600:60, 3] = 4
W1[33:600:60, 3] = 5
W1[39:600:60, 3] = 6
W1[45:600:60, 3] = 7
W1[51:600:60, 3] = 8
W1[57:600:60, 3] = 8.5
W1[4:600:60, 3] = 0.5
W1[10:600:60, 3] = 1
W1[16:600:60, 3] = 2
W1[22:600:60, 3] = 3
W1[28:600:60, 3] = 4
W1[34:600:60, 3] = 5
W1[40:600:60, 3] = 6
W1[46:600:60, 3] = 7
W1[52:600:60, 3] = 8
W1[58:600:60, 3] = 8.5
W1[:, 3] *= 0.005
# unit 4: Dg gate = descending (ball row = trail row + 1) and ball row >= 3
W1[3:60:6, 4] = -20
W1[123:180:6, 4] = 20
W1[183:240:6, 4] = 60
W1[243:300:6, 4] = 80
W1[303:360:6, 4] = 100
W1[363:420:6, 4] = 120
W1[423:480:6, 4] = 140
W1[483:540:6, 4] = 160
W1[543:600:6, 4] = 180
W1[64:120:6, 4] = -20
W1[124:180:6, 4] = -40
W1[184:240:6, 4] = -60
W1[244:300:6, 4] = -80
W1[304:360:6, 4] = -100
W1[364:420:6, 4] = -120
W1[424:480:6, 4] = -140
W1[484:540:6, 4] = -160
W1[544:600:6, 4] = -180
b1[4] = -10
# unit 5: Jg gate = ball on row 8 and trail on row 8 (just bounced off paddle)
W1[483:540:6, 5] = 20
W1[484:540:6, 5] = 20
b1[5] = -30

# ================= LAYER 2 =================
# 0 a1: m-p>1
W2[0, 0] = 2000
W2[1, 0] = -2000
W2[4, 0] = 300
b2[0] = -310
# 1 n2: m+p>18
W2[0, 1] = 2000
W2[1, 1] = 2000
W2[4, 1] = 300
b2[1] = -480
# 2 a3: m+p<-2
W2[0, 2] = -2000
W2[1, 2] = -2000
W2[4, 2] = 300
b2[2] = -320
# 3 b1: m-p<-1
W2[0, 3] = -2000
W2[1, 3] = 2000
W2[4, 3] = 300
b2[3] = -310
# 4 nb2: m+p<0
W2[0, 4] = -2000
W2[1, 4] = -2000
W2[4, 4] = 300
b2[4] = -300
# 5 b3: m+p>20
W2[0, 5] = 2000
W2[1, 5] = 2000
W2[4, 5] = 300
b2[5] = -500
# 6 track right: (x+D)-p >= 1, only if not desc and not J
W2[2, 6] = 2000
W2[1, 6] = -2000
W2[4, 6] = -300
W2[5, 6] = -300
b2[6] = -605
# 7 track left
W2[2, 7] = -2000
W2[1, 7] = 2000
W2[4, 7] = -300
W2[5, 7] = -300
b2[7] = -605
# 8 J right: x_b+x_t-2p+walls > 0, only in J
W2[3, 8] = 2000
W2[1, 8] = -4000
W2[5, 8] = 300
b2[8] = -300
# 9 J left
W2[3, 9] = -2000
W2[1, 9] = 4000
W2[5, 9] = 300
b2[9] = -300

# ================= OUTPUT =================
# right = 30*([a1]-[n2]+[a3]+[rt]+[jr]) ; left = mirror ; noop = 15
W3[0, 3] = 15
W3[1, 3] = -15
W3[2, 3] = 15
W3[6, 3] = 15
W3[8, 3] = 15
b3[3] = 45
W3[3, 1] = 15
W3[4, 1] = -15
W3[5, 1] = 15
W3[7, 1] = 15
W3[9, 1] = 15
b3[1] = 45
b3[0] = 15
b3[2] = -15
b3[4] = -15
b3[5] = -15
```