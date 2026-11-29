# Toy regression head: signed contributions through ReLU6 (v1)

Baseline: all-zero input, pre-activation [-0.5, -0.5], post [+0, +0], width +0.25. Readout weights [+1, -3]. Folded BN scale [+1, +1], bias [-0.5, -0.5]. Checks: PASSED (tolerance 1e-12).

| case | pre (ch0, ch1) | post | post change | contributions | sum | actual change | expected | reconstruction error | uncloned hook |
|---|---|---|---|---|---:|---:|---:|---:|---|
| positive_off | [-0.25, -0.5] | [+0, +0] | [+0, +0] | [+0, +0] | +0 | +0 | +0 | 0.0e+00 | [+0, +0] |
| positive_on_alone | [+1, -0.5] | [+1, +0] | [+1, +0] | [+1, +0] | +1 | +1 | +1 | 0.0e+00 | [+1, +0] |
| both_on | [+1, +1] | [+1, +1] | [+1, +1] | [+1, -3] | -2 | -2 | -2 | 0.0e+00 | [+1, +1] |

The uncloned hook shows the in-place pitfall: in `positive_off` the true pre-activation of ch0 is -0.25, but the uncloned hook reads +0 because ReLU6 overwrote it.
