# Matched attenuation of natural orientation (v1)

46 previously used boundary validation images, 736 cells.
Matched RMS, zero-mean perturbations. Both edits and the baseline share the same RGB headroom.
Primary comparison is horizontal minus vertical for mean input-53 activation over its 3×3 window.
Head-width-via-53 changes only that feature window. Direct width reads the fully edited image.
Mean edit RMS 0.004326. Mean relative changes in horizontal and vertical band energy {'horizontal': [-0.39629253006251297, 2.8290630730917966e-07], 'vertical': [4.4759396763246695e-07, -0.3819172404490332]}.
Integrity checks {'rms_mismatch': 1.862645149230957e-09, 'absolute_edit_mean': 1.9557773456302385e-10, 'identity_patch': 0.0, 'range_error': 0.0}. [4000:5000] stayed sealed.

| Metric | Horizontal attenuation | Vertical attenuation | Horizontal − vertical | Negative images |
|---|---:|---:|---:|---:|
| input53 | -0.0031 [-0.0057, -0.0004] | -0.0044 [-0.0072, -0.0017] | +0.0013 [-0.0027, +0.0057] | 25/46 |
| gate_via53 | -0.0019 [-0.0040, +0.0003] | -0.0026 [-0.0049, -0.0003] | +0.0007 [-0.0024, +0.0040] | 25/46 |
| width_via229 | -0.0005 [-0.0020, +0.0009] | -0.0013 [-0.0028, +0.0002] | +0.0008 [-0.0010, +0.0027] | 20/46 |
| head_width_via53 | +0.0043 [-0.0014, +0.0100] | +0.0064 [-0.0008, +0.0144] | -0.0021 [-0.0129, +0.0074] | 24/46 |
| head_width_direct | +0.0091 [-0.0042, +0.0226] | +0.0142 [-0.0050, +0.0369] | -0.0052 [-0.0265, +0.0131] | 23/46 |
