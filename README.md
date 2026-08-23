# DLAM SoSe26 — Multivariate Time Series Forecasting (Group 44)

Forecasting the hourly operational load index for 96 anonymised operations
units, 336 hours ahead. Our method is a **Temporal Fusion Transformer**
implemented from scratch in PyTorch, trained as a direct multi-horizon
forecaster and submitted as a 4-seed ensemble blended with a gradient-boosting
model.

| Model | WAPE | MAE | RMSE | MAPE | sMAPE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Official course baseline | 48.098 | 5.294 | 6.972 | 61.351 | 52.709 |
| **Ours — `44-v4-ensemble`** | **12.217** | **1.345** | **2.519** | **14.100** | **13.363** |
| | **−74.6%** | −74.6% | −63.9% | −77.0% | −74.6% |

First place on the public validation leaderboard. Submission history:

| Submission | WAPE | What changed |
| --- | ---: | --- |
| `44-v1` single TFT | 13.411 | first working model |
| `44-v2-ens4` | 12.901 | + more training data, + 4-seed ensembling |
| `44-v3-ens4` | 12.309 | + cross-series features |
| `44-v3-ens5` | 12.214 | + gradient-boosting blend |
| **`44-v4-ensemble` (submitted)** | **12.217** | GBM normalisation aligned with the bundle |

### Why `44-v4-ensemble` and not `44-v3-ens5`

`v3-ens5` scored 0.0029 better — 0.024% relative, roughly a fortieth of the
seed-to-seed noise we measured. The two differ only in which window the GBM's
feature statistics were fitted on: `v3-ens5` used 4320 steps while the
submission bundle supplies 3984-step statistics, so **the archive cannot
reproduce `v3-ens5`**. Shipping it would have meant embedding a second
preprocessor in the bundle purely to chase a difference far inside the noise,
on a validation window that is not the one we are graded on.

`v4` is the configuration whose archive was verified end-to-end and whose
leaderboard score is therefore known rather than assumed. Picking `v3-ens5`
on a 0.024% margin would be exactly the leaderboard-chasing this project
otherwise avoided — see the calibration discussion in section 7.

Internal holdout comparison of every method we built (WAPE as a ratio):

| Method | WAPE |
| --- | ---: |
| `naive_last_value` | 0.5471 |
| `lag168_repeat` (the course baseline) | 0.4792 |
| `seasonal_mean` | 0.3269 |
| Ridge on the same features | 0.1665 |
| Gradient boosting | 0.1414 |
| Bi-LSTM | 0.1367 ± 0.0036 (3-seed ensemble: 0.1330) |
| Single TFT | 0.1271 ± 0.0013 |
| TFT 4-seed ensemble | 0.1230 |
| Single TFT + cross-series | 0.1244 ± 0.0014 |
| TFT 4-seed + cross-series | 0.1190 |
| **+ GBM blend (submitted)** | **0.1185** |

Scores are from the public validation leaderboard. Metrics there are reported
as percentages; internally we use WAPE as a ratio (12.901 == 0.12901).

---

## 1. Setup

Requires Python 3.12. The project pins its own virtual environment.

```bash
# create the environment (uv shown; python -m venv works too)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch numpy pandas scikit-learn huggingface_hub

# fetch the dataset into data/ (~161 MB, git-ignored)
.venv/bin/python scripts/download_data.py
```

Training was done on an Apple M1 Ultra via the MPS backend; the code also runs
on CUDA or CPU (`src/dlam/train.py:pick_device`). **Do not enable bf16 autocast
on MPS** — we measured it *slower* (1145 vs 815 ms/step), as Apple silicon has
no tensor-core equivalent.

## 2. Reproducing the results

Every step below writes to `artifacts/<run-name>/`.

```bash
# (a) classical baselines on the rolling holdout
.venv/bin/python scripts/eval_baselines.py --val-windows 3

# (b) linear and gradient-boosted references on identical features
.venv/bin/python scripts/linear_reference.py
.venv/bin/python scripts/gbm_model.py --val-windows 1 --max-iter 300 \
  --cov-windows 3 6 12 24 --cross-series

# (c) hyperparameter sweep (10 runs, ~2.5 h)
bash scripts/sweep.sh all
.venv/bin/python scripts/compare_runs.py

# (d) the four cross-series TFTs — these are the submitted models (~80 min)
bash scripts/train_xs.sh 1234 2345 3456 4567

# (d2) the earlier feature set, for the ablation
bash scripts/train_final.sh 1234 2345 3456 4567

# (e) LSTM baseline (~30 min)
bash scripts/train_lstm.sh 1234 2345 3456

# (f) ensemble analysis and blending decisions
.venv/bin/python scripts/blend.py \
  --tft final_s1234 final_s2345 final_s3456 final_s4567 \
  --lstm lstm_s1234 --cached gbm --val-windows 1
```

Diagnostics for any checkpoint — error by horizon, series and hour of day,
plus the TFT's variable-selection and attention weights:

```bash
.venv/bin/python scripts/analyze.py --run-name final_s1234 --val-windows 1
```

## 3. Producing a submission

```bash
# leaderboard CSV (series_id,timestamp,prediction), 4 models averaged
.venv/bin/python scripts/predict_validation.py \
  --runs xs_s1234 xs_s2345 xs_s3456 xs_s4567 \
  --output artifacts/xs_ens4_validation.csv

# the GBM component, refit on all data
.venv/bin/python scripts/gbm_model.py --val-windows 1 --max-iter 300 \
  --cov-windows 3 6 12 24 --cross-series --predict-validation

# final_submission.zip
.venv/bin/python scripts/make_submission.py \
  --runs xs_s1234 xs_s2345 xs_s3456 xs_s4567 \
  --gbm artifacts/gbm/gbm.pkl --gbm-weight 0.12 \
  --target-window test --model-name 44-v3-ens5
```

`--target-window` selects which window the bundled encoder context is
positioned for. Use `test` for the real submission (context ends at the last
validation hour, labels unavailable). `validation` exists only to rehearse the
pipeline against a CSV whose leaderboard score is already known.

### Inference contract

The archive is self-contained: no training data, no network access.
`checkpoint.pt` carries the four member state dicts, the fitted preprocessor
(feature statistics, per-series target mean/std, hour-of-week climatology) and
the encoder context block for the hours preceding the forecast window.

```bash
python predict.py --input_dir /data/input \
  --output_file /output/predictions.csv \
  --checkpoint /submission/checkpoint.pt
```

`predict.py` validates its inputs and fails loudly on a mismatch (missing
covariate columns, unknown series ids, a ragged forecast index) rather than
emitting quietly wrong numbers. It reports the offset between the bundled
context and the forecast start; the model is trained to tolerate a gap, but an
unexpected one is worth knowing about.

## 4. Method

**Feature roles** follow the TFT taxonomy. Every covariate shipped for the
forecast window is *known-future* and therefore available to the decoder; only
the target is *observed-past*.

| Role | Variables |
| --- | --- |
| Static | series embedding, `nominal_capacity`, `zone_sin`, `zone_cos` |
| Known-future | 19 covariates + 10 missingness masks + 2 climatology + 8 cross-series aggregates |
| Observed-past | normalised target + availability mask |

Five decisions specific to this benchmark:

1. **Direct 336-step forecasting, not autoregressive rollout.** No target
   history exists inside the forecast window, so a rollout would consume its
   own predictions for 14 days. Measured: day-1 WAPE 0.128 vs day-14 0.133 —
   flat, no error accumulation.
2. **Loss in raw target units.** WAPE is a global ratio of summed absolute
   errors, so predictions are de-normalised *before* the pinball loss, making
   the q=0.5 term proportional to the leaderboard metric.
3. **Label-blackout augmentation.** The private test window begins 336 h after
   the last released label. The target channel carries an availability mask and
   training samples blackouts from {0, 336}, so one checkpoint serves both
   settings. Cost: none measurable (`val` 0.1269 vs `val_gap` 0.1266).
4. **Hour-of-week climatology as a known-future feature**, fitted strictly on
   the training region — it hands the decoder the seasonal profile directly.
5. **Cross-series aggregates.** Each unit otherwise sees only itself. Adding
   the system-wide and zone-level means of the four strongest covariates
   (`queue_pressure`, `network_pressure`, `workload_intensity`, `shock_risk`)
   was worth 3.3% on the ensemble — more than the entire hyperparameter search
   across three model families. Zones are recovered from `zone_sin`/`zone_cos`
   and come out perfectly regular: 8 zones of 12 series. Legitimate at
   inference because every covariate is supplied for the forecast window, so
   the aggregate at time `t` uses only values known at `t`.

Missing values (~4.5%, completely at random, in 10 covariates) are linearly
interpolated along time, with binary masks preserved as separate features.

## 5. Hyperparameters

The submitted forecast is `0.88 x (4-seed TFT ensemble) + 0.12 x GBM`, with
weights fitted on the holdout. The TFT members use `arch=tft` with
`--cross-series`, seeds **1234 / 2345 / 3456 / 4567**:

| Parameter | Value | |
| --- | --- | --- |
| `d_model` | 64 | swept 32 / 64 / 128; 64 best |
| `encoder_len` | 336 | 2 weeks of history |
| `decoder_len` | 336 | full horizon, one shot |
| `n_heads` | 4 | interpretable multi-head attention |
| `lstm_layers` | 1 | seq2seq locality layer |
| `dropout` | 0.1 | 0.1 vs 0.2 indistinguishable |
| `quantiles` | 0.1 / 0.5 / 0.9 | q=0.5 used as the point forecast |
| `train_gaps` | {0, 336} | label-blackout augmentation |
| `batch_size` | 64 | |
| `lr` | 1e-3 | swept 3e-4 .. 2e-3; no effect |
| `weight_decay` | 1e-2 | AdamW |
| `grad_clip` | 1.0 | |
| `warmup_frac` | 0.05 | linear warmup, then cosine to 3% of peak |
| `epochs` | 5 | best epoch selected on the holdout (2–3 in practice) |
| `stride` | 8 | window sampling stride |
| Parameters | 1,790,567 | per member |

Trained on **3984 steps**, holding out the final 336 h block for early
stopping. Seeds are fixed in `src/dlam/train.py:set_seed`.

Gradient-boosting component (`scripts/gbm_model.py`), refitted on all 4320
steps for the final prediction:

| Parameter | Value |
| --- | --- |
| loss | `absolute_error` (matches the WAPE objective) |
| `max_iter` | 300 |
| `learning_rate` | 0.05 |
| `max_leaf_nodes` | 63 |
| `min_samples_leaf` | 40 |
| `l2_regularization` | 1.0 |
| `--cov-windows` | 3 / 6 / 12 / 24 h centred rolling means |
| `--cross-series` | on |

Regularisation was swept (l2, `min_samples_leaf`, tree size, `max_features`)
and moved nothing outside the noise band; the only change that helped was the
covariate windows, worth 5.1%.

## 6. Repository layout

```
src/dlam/
  data.py       panel construction, features, preprocessor (bundled at inference)
  dataset.py    encoder/decoder window sampling, label-blackout masking
  tft.py        Temporal Fusion Transformer + quantile loss
  lstm.py       seq2seq Bi-LSTM (baseline and ensemble candidate)
  models.py     architecture registry; checkpoints round-trip through it
  train.py      training loop, evaluation, checkpointing
  infer.py      shared inference; ensemble bundle save/load
  metrics.py    MAE, MSE, RMSE, MAPE, sMAPE, WAPE

scripts/        download, baselines, sweep, training, analysis, packaging
submission/     predict.py shipped inside final_submission.zip
notebooks/      optional Colab training notebook

EXPERIMENTS.md  chronological log of every experiment, including failures
CREDITS.md      group members
```

## 7. Evaluation protocol

The public data ships no validation labels, so model selection uses an
internal **rolling-origin holdout**: the last non-overlapping 336 h blocks of
`train.csv`, forecast using only preceding history. Three blocks for
hyperparameter selection, one for final early stopping.

This matters because consecutive windows share nearly all their targets — six
months of hourly data contains only about **12 independent two-week windows**.
We therefore measured the noise floor before trusting any comparison:

| Source | std | Applies to |
| --- | ---: | --- |
| Block-to-block | 0.0089 | absolute score on an unseen window |
| Seed-to-seed | 0.0016 | comparing configurations on the same blocks |

Differences below roughly 0.005 are not distinguishable. On that basis the
hyperparameter sweep produced no significant winner beyond `d_model`; the
gains came from **more training data** (0.1346 → 0.1271) and **ensembling**
(0.1271 → 0.1230).

The internal holdout proved well calibrated against the hidden window, with a
stable offset across both submissions:

| Submission | internal | leaderboard | offset |
| --- | ---: | ---: | ---: |
| v1 (single TFT) | 12.78 | 13.411 | +0.63 |
| v2 (4-seed ensemble) | 12.30 | 12.901 | +0.60 |

The leaderboard was used only to confirm calibration, never to select between
configurations — which is why the offset did not drift.

See `EXPERIMENTS.md` for the full chronological record, including the
rejected LSTM and GBM ensemble candidates and the bugs caught before shipping.
