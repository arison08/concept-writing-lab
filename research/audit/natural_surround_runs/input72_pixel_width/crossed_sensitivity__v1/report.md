# Crossed recipient and perturbation sensitivity test

Exploratory development on 333 saved cells and 46 perturbation-bank images. Each fold held out whole images for both the recipient and perturbation bank. Each bank image supplied its first available cell. Same-image donor and recipient pairs were excluded. Each scale used 2,738 recipient–perturbation pairs, scored in both swap directions. Exact local head responses are the reference. No images were opened.

| Model | ¼× MAE [95% interval] | 1× MAE [95% interval] | 2× MAE [95% interval] |
|---|---:|---:|---:|
| Zero | 0.0588 [0.0493, 0.0687] | 0.2340 [0.1965, 0.2735] | 0.4803 [0.4075, 0.5556] |
| Average full sensitivity | 0.0600 [0.0545, 0.0661] | 0.2370 [0.2150, 0.2617] | 0.4724 [0.4272, 0.5231] |
| Eight starting gates | 0.0226 [0.0201, 0.0253] | 0.1176 [0.1042, 0.1313] | 0.3091 [0.2734, 0.3461] |
| Eight measured sensitivities | 0.0204 [0.0185, 0.0224] | 0.1105 [0.0986, 0.1229] | 0.2989 [0.2648, 0.3338] |
| Three spatial patterns | 0.0301 [0.0274, 0.0332] | 0.1353 [0.1220, 0.1489] | 0.3208 [0.2869, 0.3563] |
| Full local sensitivity | 0.0080 [0.0069, 0.0091] | 0.0867 [0.0755, 0.0981] | 0.2806 [0.2462, 0.3159] |

The gate model reads eight measured initial ReLU6 regimes and uses training-fold average Hardswish slopes. The spatial model projects the measured eight-channel sensitivity map onto three components learned from training recipients. It is a compression test with access to the held-out sensitivity map. The full linear estimate uses all measured slopes and regimes. Intervals resample recipient images conditional on this fixed perturbation bank.

| Paired MAE difference | ¼× | 1× | 2× |
|---|---:|---:|---:|
| Eight starting gates minus average | -0.0374 [-0.0416, -0.0336] | -0.1194 [-0.1364, -0.1030] | -0.1633 [-0.1975, -0.1295] |
| Eight measured sensitivities minus eight starting gates | -0.0021 [-0.0034, -0.0010] | -0.0070 [-0.0121, -0.0028] | -0.0102 [-0.0186, -0.0028] |
| Three spatial patterns minus eight measured sensitivities | 0.0097 [0.0080, 0.0115] | 0.0247 [0.0186, 0.0315] | 0.0219 [0.0102, 0.0346] |

The starting gates explain much more than the average sensitivity. Full local sensitivity had the lowest error at each scale. Its error grows faster than perturbation size, consistent with a larger departure from the local approximation under stronger changes.
