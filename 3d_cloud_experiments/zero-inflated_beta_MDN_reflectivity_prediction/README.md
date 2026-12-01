# EarthCARE Reflectivity ZI-Beta Mixture Experiment

This experiment predicts an independent probabilistic distribution of EarthCARE CPR
radar reflectivity at each vertical level from a collocated GOES ABI chip. It reuses
the FCN encoder and `DenseProfileDecoder`, gathers decoder features only at EarthCARE
track pixels during training, and applies a sparse zero-inflated beta-mixture head.

This first experiment predicts reflectivity only. It does not predict Doppler
velocity, cloud water content, or a physically coherent jointly sampled 3D field.
The altitude distributions are conditionally independent given shared spatial
features.

## Data Contract

Each trusted NPZ file contains:

| Field | Shape | Meaning |
| --- | --- | --- |
| `chip` | `(128,128,22)` | Raw collocated ABI chip |
| `data['cloud_radar_reflectivity_1km']` | `(T,206)` | CPR reflectivity in dBZ |
| `data['chip_row_idx']`, `data['chip_col_idx']` | `(T,)` | Track pixel coordinates |
| `data['height']` | `(T,206)` | Descending heights, initially 100 m spacing |

The ABI channels are selected in this exact order:

```text
[2, 3, 1, 5, 6, 7, 4, 9, 10, 11, 12, 14, 15, 16]
```

`AbiToaTransform` then performs the repository's existing reflectance/brightness
temperature conversion and scaling. The chip must already match `IMG_SIZE`; no
image-only spatial resize or augmentation is allowed because it would break track
alignment.

## Target Convention

The provisional experiment floor is **-60 dBZ**, not the approximately -35 dBZ
nominal radar detection limit. At valid, in-chip EarthCARE profile-height locations:

- NaN/missing reflectivity is mapped to -60 dBZ when `NAN_TO_FLOOR: True`.
- Finite values below -60 dBZ are clipped to -60 dBZ and separately counted.
- Values equal to -60 dBZ are zero events.
- A physical 0 dBZ value is a detected positive target.
- Values above the configured +40 dBZ ceiling are rejected, not clipped.
- Unsupervised image pixels are absent from the sparse target and never mapped to
  -60 dBZ.

NaNs can represent clear sky, QC failures, or ground clutter. Treating all NaNs as
floor events is a deliberate provisional convention, not a claim that every NaN is
clear sky. The dataset keeps raw observations and supports a future separate quality
mask through `QUALITY_MASK_KEY` and `QUALITY_VALID_VALUES`.

For detected values:

```text
y = (dBZ - floor) / (ceiling - floor)
```

The zero label is determined before detected values are clamped to
`[epsilon, 1-epsilon]`, so the beta density never sees an endpoint.

Profiles mapping to the same GOES pixel are preserved in original track order. No
binary voting or dBZ averaging is performed. `DUPLICATE_WEIGHTING: profile` gives
each observed bin one vote; `pixel` divides each height's weight among profiles at
the same pixel.

## Distribution And Loss

For each supervised profile and height the head predicts one zero-mass logit and,
for each of K components, a weight logit and raw alpha/beta values:

```text
pi0 = sigmoid(logit0)
w = softmax(weight_logits)
alpha, beta = softplus(raw) + min_concentration
```

The model is:

```text
P(Y=0|X) = pi0
p(y|X) = (1-pi0) sum_k w_k BetaPDF(y; alpha_k, beta_k), 0<y<1
```

Zero and detected negative log likelihoods are:

```text
-log(pi0)
-log(1-pi0) - logsumexp_k(log(w_k) + logBetaPDF_k(y))
```

All likelihood operations run in float32 using `logsigmoid`, `log_softmax`,
`logsumexp`, and `lgamma`, including under mixed precision. Invalid bins are selected
out before density evaluation. An empty supervised batch returns differentiable zero.

K=3 is the default (`1 + 3*K = 10` outputs per height); K=1 is supported as an
ablation.

## Prediction Means

Inference writes:

- `pi0`
- `detection_probability = 1-pi0`
- conditional mean `sum_k w_k alpha_k/(alpha_k+beta_k)`
- conditional mean dBZ
- unconditional mean of the capped-dBZ representation

For the default bounds:

```text
conditional_mean_dbz = -60 + 100 * conditional_mean_y
unconditional_mean_dbz = -60 + 100 * (1-pi0) * conditional_mean_y
```

These are means under the chosen affine dBZ representation. They are **not means of
linear radar reflectivity factor Z**.

## Configuration

Important settings in `reflectivity_fcn_smoke.yaml`:

| Key | Default | Purpose |
| --- | --- | --- |
| `MODEL.MIXTURE_COMPONENTS` | `3` | Number of beta components; 1 or 3 |
| `REFLECTIVITY.FLOOR_DBZ` | `-60` | Point-mass/capped lower bound |
| `REFLECTIVITY.CEILING_DBZ` | `40` | Normalization ceiling |
| `REFLECTIVITY.EPSILON` | `1e-5` | Beta endpoint protection |
| `REFLECTIVITY.NAN_TO_FLOOR` | `True` | Provisional missing-to-floor policy |
| `REFLECTIVITY.DUPLICATE_WEIGHTING` | `profile` | Observation or pixel-balanced weights |
| `DATA.VAL_DATA_PATHS` | separate directory | Independent validation split |
| `DATA.TEST_DATA_PATHS` | separate directory | Independent test split |
| `MODEL.INFERENCE_CHUNK_SIZE` | `512` | Full-image pixel chunk size |

The datamodule rejects overlap by resolved file, sample filename, and configured
split group. The default group uses observation date from `requested_scan_time`.
Orbit-level checking can be enabled when an orbit identifier is added to the NPZ
metadata; current files do not expose one.

## Commands

Run these from the repository root. First generate small synthetic fixtures:

```bash
.venv/bin/python 3d_cloud_experiments/zero-inflated_beta_MDN_reflectivity_prediction/generate_synthetic_data.py \
  --output-dir 3d_cloud_experiments/zero-inflated_beta_MDN_reflectivity_prediction/synthetic_data
```

Inspect a packed batch:

```bash
.venv/bin/python 3d_cloud_experiments/zero-inflated_beta_MDN_reflectivity_prediction/ptc_cli_reflectivity.py \
  --config-path 3d_cloud_experiments/zero-inflated_beta_MDN_reflectivity_prediction/reflectivity_fcn_smoke.yaml \
  --mode inspect
```

CPU smoke training:

```bash
.venv/bin/python 3d_cloud_experiments/zero-inflated_beta_MDN_reflectivity_prediction/ptc_cli_reflectivity.py \
  --config-path 3d_cloud_experiments/zero-inflated_beta_MDN_reflectivity_prediction/reflectivity_fcn_smoke.yaml \
  --mode fit --device cpu --epochs 2
```

Resume training:

```bash
.venv/bin/python 3d_cloud_experiments/zero-inflated_beta_MDN_reflectivity_prediction/ptc_cli_reflectivity.py \
  --config-path 3d_cloud_experiments/zero-inflated_beta_MDN_reflectivity_prediction/reflectivity_fcn_smoke.yaml \
  --mode fit --device cpu --checkpoint PATH_TO_LAST_CKPT
```

Validate or test:

```bash
.venv/bin/python 3d_cloud_experiments/zero-inflated_beta_MDN_reflectivity_prediction/ptc_cli_reflectivity.py \
  --config-path 3d_cloud_experiments/zero-inflated_beta_MDN_reflectivity_prediction/reflectivity_fcn_smoke.yaml \
  --mode validate --device cpu --checkpoint PATH_TO_LAST_CKPT

.venv/bin/python 3d_cloud_experiments/zero-inflated_beta_MDN_reflectivity_prediction/ptc_cli_reflectivity.py \
  --config-path 3d_cloud_experiments/zero-inflated_beta_MDN_reflectivity_prediction/reflectivity_fcn_smoke.yaml \
  --mode test --device cpu --checkpoint PATH_TO_LAST_CKPT
```

Track inference, optionally adding chunked full-image summaries:

```bash
.venv/bin/python 3d_cloud_experiments/zero-inflated_beta_MDN_reflectivity_prediction/infer_reflectivity.py \
  --config-path 3d_cloud_experiments/zero-inflated_beta_MDN_reflectivity_prediction/reflectivity_fcn_smoke.yaml \
  --device cpu --checkpoint PATH_TO_LAST_CKPT
```

## Output Schema

Each inference NPZ has track arrays with dimensions `(track, height)`:

```text
pi0, detection_probability
conditional_mean_dbz, unconditional_mean_dbz
observed_raw_dbz, observed_valid, observed_zero_event
height, track_row, track_col
```

Scalar metadata include `floor_dbz`, `ceiling_dbz`, `units`, and
`mean_definition`. With `--full-image`, summary arrays use `(height,row,col)`.

## Limitations And Next Steps

- Synthetic and tiny-chip overfit runs verify software, not scientific skill.
- The provisional NaN policy conflates no echo, QC failure, and clutter.
- Add product-specific QC and censoring masks before scientific training.
- Add EarthCARE orbit/granule IDs to manifests and hold out complete orbits.
- Evaluate independently by date/orbit and report calibration and detection skill.
- SatVision-TOA can replace the FCN encoder when compatible checkpoint weights are
  supplied; this experiment does not assume they exist.
- Conditional independence across heights/pixels does not produce coherent joint 3D
  samples. A future structured model is needed for that goal.
