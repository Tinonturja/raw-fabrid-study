# Unit-level, leave-one-out and bank-seed analyses (saved results only)

## Protocol 5, R2 - R1 whole-frame pixel AP, unit by unit (primary WRN-50 PatchCore-style)

Unit bootstrap = units resampled with equal weight. For VisA this is a SENSITIVITY analysis that treats the 12 categories as the resampled units; it is distinct from the paper's primary procedure, which resamples images within each fixed category. Estimates reproduce the published primary values exactly. 'rule criterion' = estimate <= -0.01 and interval upper end < 0.


### rawfabrid

mean -0.0282, unit-bootstrap 95% [-0.0422, -0.0185], negative in 7/7, sign-flip p = 0.016

| unit | effect | mean without it | 95% without it | rule criterion (<= -0.01, CI < 0) without it |
|---|---|---|---|---|
| Rollo1A | -0.0162 | -0.0302 | [-0.0465, -0.0193] | met |
| Rollo2A | -0.0164 | -0.0301 | [-0.0465, -0.0192] | met |
| Rollo3A | -0.0325 | -0.0275 | [-0.0442, -0.0178] | met |
| Rollo4A | -0.0223 | -0.0292 | [-0.0459, -0.0181] | met |
| Rollo5A | -0.0196 | -0.0296 | [-0.0460, -0.0183] | met |
| Rollo6A | -0.0219 | -0.0292 | [-0.0456, -0.0183] | met |
| Rollo7A | -0.0684 | -0.0215 | [-0.0263, -0.0178] | met |

### tsfabrics

mean -0.0112, unit-bootstrap 95% [-0.0199, -0.0011], negative in 5/7, sign-flip p = 0.109

| unit | effect | mean without it | 95% without it | rule criterion (<= -0.01, CI < 0) without it |
|---|---|---|---|---|
| C1 | -0.0247 | -0.0089 | [-0.0182, +0.0005] | NOT met |
| C2 | -0.0213 | -0.0095 | [-0.0195, +0.0004] | NOT met |
| C4 | +0.0048 | -0.0138 | [-0.0226, -0.0044] | met |
| C5 | +0.0054 | -0.0139 | [-0.0226, -0.0046] | met |
| C6 | -0.0244 | -0.0090 | [-0.0182, +0.0003] | NOT met |
| C7 | -0.0158 | -0.0104 | [-0.0202, -0.0004] | met |
| C9 | -0.0021 | -0.0127 | [-0.0224, -0.0027] | met |

### visa

mean -0.0268, unit-bootstrap 95% [-0.0404, -0.0125], negative in 10/12, sign-flip p = 0.009

| unit | effect | mean without it | 95% without it | rule criterion (<= -0.01, CI < 0) without it |
|---|---|---|---|---|
| candle | -0.0261 | -0.0269 | [-0.0412, -0.0110] | met |
| capsules | -0.0650 | -0.0233 | [-0.0362, -0.0085] | met |
| cashew | -0.0238 | -0.0271 | [-0.0422, -0.0107] | met |
| chewinggum | -0.0485 | -0.0248 | [-0.0394, -0.0087] | met |
| fryum | +0.0027 | -0.0295 | [-0.0439, -0.0133] | met |
| macaroni1 | -0.0199 | -0.0274 | [-0.0424, -0.0107] | met |
| macaroni2 | -0.0537 | -0.0244 | [-0.0386, -0.0090] | met |
| pcb1 | -0.0413 | -0.0255 | [-0.0400, -0.0092] | met |
| pcb2 | -0.0456 | -0.0251 | [-0.0395, -0.0092] | met |
| pcb3 | -0.0232 | -0.0271 | [-0.0416, -0.0109] | met |
| pcb4 | -0.0064 | -0.0287 | [-0.0422, -0.0126] | met |
| pipe_fryum | +0.0293 | -0.0319 | [-0.0430, -0.0206] | met |

## E2: how much do the three bank seeds move each estimand?

Seeds change window choice, vector sampling and the final subsample; the 80 source images per unit are fixed (seed 13018). The spread is therefore conditional on those source images and does not cover source-image selection; it is not a bound of any kind on full bank-construction variability.

| dataset | family | estimand | mean | between-unit SD | mean within-unit seed SD | max seed range in any unit | CI units only | CI units + seeds (two-stage) |
|---|---|---|---|---|---|---|---|---|
| rawfabrid | DINOv2 | E_bank,full | +0.131 | 0.041 | 0.020 | 0.105 | [+0.106, +0.160] | [+0.106, +0.163] |
| rawfabrid | DINOv2 | E_bank,tile | +0.035 | 0.052 | 0.014 | 0.061 | [-0.002, +0.070] | [-0.000, +0.073] |
| rawfabrid | DINOv2 | E_layout,matched | -0.046 | 0.107 | 0.018 | 0.065 | [-0.122, +0.016] | [-0.125, +0.016] |
| rawfabrid | DINOv2 | E_layout,tilebank | +0.177 | 0.118 | 0.015 | 0.053 | [+0.106, +0.263] | [+0.105, +0.263] |
| rawfabrid | WRN-50 | E_bank,full | -0.006 | 0.009 | 0.011 | 0.065 | [-0.013, -0.001] | [-0.015, +0.001] |
| rawfabrid | WRN-50 | E_bank,tile | -0.044 | 0.025 | 0.009 | 0.056 | [-0.063, -0.029] | [-0.063, -0.027] |
| rawfabrid | WRN-50 | E_layout,matched | +0.024 | 0.014 | 0.009 | 0.053 | [+0.017, +0.035] | [+0.016, +0.037] |
| rawfabrid | WRN-50 | E_layout,tilebank | -0.031 | 0.015 | 0.003 | 0.012 | [-0.041, -0.022] | [-0.042, -0.022] |
| visa | DINOv2 | E_bank,full | +0.223 | 0.187 | 0.038 | 0.250 | [+0.120, +0.323] | [+0.118, +0.321] |
| visa | DINOv2 | E_bank,tile | -0.293 | 0.175 | 0.019 | 0.101 | [-0.400, -0.203] | [-0.388, -0.199] |
| visa | DINOv2 | E_layout,matched | +0.091 | 0.154 | 0.036 | 0.122 | [+0.007, +0.177] | [+0.006, +0.179] |
| visa | DINOv2 | E_layout,tilebank | +0.131 | 0.121 | 0.021 | 0.168 | [+0.061, +0.197] | [+0.065, +0.194] |
| visa | WRN-50 | E_bank,full | +0.024 | 0.021 | 0.024 | 0.165 | [+0.013, +0.035] | [+0.010, +0.038] |
| visa | WRN-50 | E_bank,tile | -0.055 | 0.083 | 0.021 | 0.149 | [-0.101, -0.013] | [-0.102, -0.011] |
| visa | WRN-50 | E_layout,matched | +0.083 | 0.040 | 0.021 | 0.144 | [+0.064, +0.107] | [+0.062, +0.107] |
| visa | WRN-50 | E_layout,tilebank | -0.059 | 0.038 | 0.006 | 0.031 | [-0.082, -0.041] | [-0.081, -0.041] |

For VisA the paper's E2 intervals resample images within categories; the category bootstrap here is a separate sensitivity analysis. 'Two-stage' resamples units, then seeds within each unit (seeds are nested in units because each unit's banks are built for that unit). WRN-50 exceptions: within-unit seed SD is comparable to between-unit SD for several WRN-50 estimands, and the RAW-FABRID WRN-50 E_bank,full interval includes zero once seeds are resampled.


## AITEX: Protocol 5 primary contrast under three coreset/sampling seeds

| detector | seed | R1 | R2 | R2 - R1 | 95% (strip bootstrap, bank fixed) |
|---|---|---|---|---|---|
| patchcore | seed13017 | 0.0363 | 0.0360 | -0.00033 | [-0.0028, +0.0010] |
| patchcore | seed13027 | 0.0337 | 0.0336 | -0.00001 | [-0.0024, +0.0013] |
| patchcore | seed13037 | 0.0364 | 0.0353 | -0.00109 | [-0.0042, +0.0008] |
| gauss | seed13017 | 0.0265 | 0.0257 | -0.00083 | [-0.0030, -0.0002] |
| gauss | seed13027 | 0.0264 | 0.0256 | -0.00081 | [-0.0029, -0.0002] |
| gauss | seed13037 | 0.0262 | 0.0254 | -0.00078 | [-0.0028, -0.0002] |
