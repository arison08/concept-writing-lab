# Matched attenuation of natural orientation (smoke_v1)

2 previously used boundary discovery images, 32 cells.
Matched RMS, zero-mean perturbations. Both edits and the baseline share the same RGB headroom.
Primary comparison is horizontal minus vertical for mean input-53 activation over its 3×3 window.
Head-width-via-53 changes only that feature window. Direct width reads the fully edited image.
Mean edit RMS 0.004087. Mean relative changes in horizontal and vertical band energy {'horizontal': [-0.3397780128165303, -3.2764646281192164e-06], 'vertical': [-6.770413603015124e-06, -0.452390942600987]}.
Integrity checks {'rms_mismatch': 4.656612873077393e-10, 'absolute_edit_mean': 5.587935322792781e-11, 'identity_patch': 0.0, 'range_error': 0.0}. [4000:5000] stayed sealed.

| Metric | Horizontal attenuation | Vertical attenuation | Horizontal − vertical | Negative images |
|---|---:|---:|---:|---:|
| input53 | +0.0011 [-0.0003, +0.0025] | -0.0117 [-0.0217, -0.0018] | +0.0128 [+0.0015, +0.0241] | 0/2 |
| gate_via53 | +0.0027 [+0.0004, +0.0050] | -0.0095 [-0.0195, +0.0005] | +0.0122 [-0.0001, +0.0245] | 1/2 |
| width_via229 | +0.0005 [+0.0000, +0.0009] | -0.0045 [-0.0096, +0.0006] | +0.0050 [-0.0006, +0.0105] | 1/2 |
| head_width_via53 | -0.0048 [-0.0095, -0.0002] | +0.0183 [-0.0027, +0.0392] | -0.0231 [-0.0487, +0.0025] | 1/2 |
| head_width_direct | +0.0040 [-0.0228, +0.0307] | +0.0292 [+0.0071, +0.0514] | -0.0253 [-0.0742, +0.0236] | 1/2 |
