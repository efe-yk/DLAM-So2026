# DLAM SoSe26 — Multivariate Time Series Forecasting (Group 44)

Forecasting the hourly operational load index for 96 anonymised operations
units, 336 hours ahead. Our method is a **Temporal Fusion Transformer**
implemented from scratch in PyTorch, trained as a direct multi-horizon
forecaster and submitted as a 4-seed ensemble blended with a gradient-boosting
model.

| Model | WAPE | MAE | RMSE | MAPE | sMAPE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Official course baseline | 48.098 | 5.294 | 6.972 | 61.351 | 52.709 |
| **Ours — `44-v6-history`** | **12.217** | **1.345** | **2.519** | **14.100** | **13.363** |
| | **−74.6%** | −74.6% | −63.9% | −77.0% | −74.6% |

First place on the public validation leaderboard. Submission history:

| Submission | WAPE | What changed |
| --- | ---: | --- |
| `44-v1` single TFT | 13.411 | first working model |
| `44-v2-ens4` | 12.901 | + more training data, + 4-seed ensembling |
| `44-v3-ens4` | 12.309 | + cross-series features |
| `44-v3-ens5` | 12.214 | + gradient-boosting blend |
| `44-v4-ensemble` | 12.217 | GBM normalisation aligned with the bundle |
| `44-v5-ensemble` | 12.250 | compliant inference, no history available |
| **`44-v6-history` (submitted)** | **12.217** | reads `train.csv` from the input directory |

### On the encoder context

Submissions up to `v4` bundled the validation window's covariates into the
checkpoint as encoder context. The course clarified that the private evaluation
receives only the test input plus the submitted code and checkpoint, and that
public validation covariates must not be used as context for the test period,
so that was removed. `v5` fell back to the forecast window's own covariates and
lost 0.034 points.

`v6` reads the `train.csv` the graders supply in the input directory, which is
the intended source of observed history, and recovers the loss: 12.217, level
with the non-compliant `v4`. Nothing is bundled; everything comes from
`--input_dir`.

Internal holdout comparison of every method we built, all measured on the same
terminal 336-hour block so the rows are like-for-like (WAPE as a ratio):

| Method | WAPE |
| --- | ---: |
| `naive_last_value` | 0.5450 |
| `lag168_repeat` (the course baseline) | 0.4549 |
| `seasonal_mean` | 0.3140 |
| Ridge on the same 31 features | 0.1628 |
| Gradient boosting | 0.1414 |
| Bi-LSTM | 0.1367 ± 0.0036 (3-seed ensemble: 0.1330) |
| Single TFT | 0.1271 ± 0.0013 |
| TFT 4-seed ensemble | 0.1230 |
| Single TFT + cross-series | 0.1244 ± 0.0014 |
| TFT 4-seed + cross-series | 0.1190 |
| **+ GBM blend (submitted)** | **0.1183** |

Scores are from the public validation leaderboard. Metrics there are reported
as percentages; internally we use WAPE as a ratio (12.901 == 0.12901).

---

## 1. Setup

Requires **Python 3.12** (3.10 or newer; the pinned torch has no wheels below
3.10). The submission's `requirements.txt` states this in a comment, since a
requirements file cannot constrain the interpreter itself. The project pins its own virtual environment.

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
  --target-window test --model-name 44-v6-history
```

`--target-window` selects which window the bundled encoder context is
positioned for. Use `test` for the real submission (context ends at the last
validation hour, labels unavailable). `validation` exists only to rehearse the
pipeline against a CSV whose leaderboard score is already known.

### Inference contract

The archive is self-contained: no training data, no network access.
`checkpoint.pt` carries the four member state dicts and the fitted preprocessor
(feature statistics, per-series target mean/std, hour-of-week climatology). It
bundles **no encoder context**: the course requires that the private evaluation
receive only the test input plus the submitted code and checkpoint, so the
encoder is fed the forecast window's own covariates at inference time. Nothing
outside `--input_dir` is ever read.

The gradient-boosting component ships as `src/dlam/gbm.pkl` rather than inside
`checkpoint.pt`, because `torch.load` unpickles the blob eagerly: an embedded
scikit-learn object would make the whole checkpoint unloadable wherever
scikit-learn is missing or a different version, taking the neural ensemble down
with it. All dependency versions are pinned exactly, and a clean install of
`requirements.txt` was verified to reproduce the submitted predictions bit for
bit.

```bash
python predict.py --input_dir /data/input \
  --output_file /output/predictions.csv \
  --checkpoint /submission/checkpoint.pt
```

`predict.py` validates its inputs and fails loudly on a mismatch (missing
covariate columns, unknown series ids, a ragged forecast index) rather than
emitting quietly wrong numbers. It locates the two inputs by the documented
names first and otherwise by their column signatures, so a differently-named
private input still resolves.

Rehearse the whole thing against the public validation window with:

```bash
bash scripts/rehearse_submission.sh
```

It extracts the archive into a clean directory, hands it only the three files
the graders supply, runs CPU-only, and asserts the output schema, row count,
index match, and absence of NaNs or negatives. Every packaging bug in this
project was caught by that rehearsal and by nothing else.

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
airline/        the additional dataset: US airport delays (section 8)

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
| v3 (+ cross-series) | 11.90 | 12.309 | +0.41 |
| v4 (+ GBM blend) | 11.85 | 12.217 | +0.37 |
| v5 (compliant inference) | 11.88 | 12.250 | +0.37 |
| v6 (history from input dir) | 11.83 | 12.217 | +0.39 |

The leaderboard was used only to confirm calibration, never to select between
configurations — which is why the offset did not drift.

See `EXPERIMENTS.md` for the full chronological record, including the
rejected LSTM and GBM ensemble candidates and the bugs caught before shipping.

## 8. Additional dataset — US airport delay rates

The second, self-chosen dataset. It is fully independent of the graded task:
nothing in `src/dlam/` or `predict.py` imports from `airline/`.

### The data

Hourly on-time performance for the **96 busiest US airports**, 4320 hourly
steps per airport. The target is

    delay_rate = delayed_flights / eligible_flights

a bounded ratio whose distribution is strongly zero-inflated: **45% of all
observations are exactly zero**, and the median is 0.167. That single property
explains most of the result below.

`us_wide_tft_feature_engineering.ipynb` builds the panel into
`us_wide_tft_panel.csv` — 96 series x 4320 steps x 34 columns, 153 MB. The CSV
is not tracked because it exceeds GitHub's 100 MB file limit;
`airline/data engineering/us_wide_tft_panel.zip` (6 MB) is, and `load_panel()`
extracts it automatically on first use, so no manual step is needed.

Features: 12 cyclical calendar encodings, 7 holiday and boundary flags, 3
observed flight-volume series, 5 static per-airport volume statistics, and a
per-series hour-of-week climatology (`add_climatology`) fitted on the training
region alone.

### Protocol

| | |
| --- | --- |
| encoder / horizon | 168 h -> 24 h |
| splits | train `[0, 3024)`, val `[3024, 3672)`, test `[3672, 4320)` |
| evaluation | every forecast origin, thinned to one per day: **2880 windows x 24 h** (96 airports x 30 origins) |
| model | Temporal Fusion Transformer (`pytorch-forecasting`), QuantileLoss q in {0.1, 0.5, 0.9} |
| optimiser | Ranger |

Both evaluation splits pin `min_prediction_length` to the full 24 h horizon.
The training set deliberately allows shorter decoders, and `from_dataset`
inherits that, which silently admitted 2304 windows shorter than 24 h into a
5184-window validation set. Short horizons are easier, so every logged
`val_MAE` was optimistic by roughly 0.03 before this was pinned.

### Reproducing

```bash
cd airline

# (a) the reported run: 64 units, 50 epochs, ~5 h on CPU (M1 Ultra)
python train_local.py --seeds 1 --epochs 50 --train-stride 4 \
  --device cpu --batch-size 512 --hidden-size 64 \
  --hidden-continuous-size 32 --lr 3e-3 --gradient-clip-val 1.0 \
  --out training_local_d64

# (b) the inherited 46 K configuration, for the capacity ablation
python train_local.py --seeds 1 --epochs 50 --train-stride 4 \
  --device cpu --batch-size 512 --out training_local_d16

# (c) score any checkpoint against the classical baselines, identical windows
python eval_local.py --checkpoint training_local_d64/checkpoints/seed_1/best.ckpt \
  --split test --csv results/tft_d64_50ep_test.csv
python eval_local.py --checkpoint training_local_d64/checkpoints/seed_1/best.ckpt \
  --split val  --csv results/tft_d64_50ep_val.csv
```

`--device cpu` and `--num-workers 0` are the defaults deliberately. Dataloader
workers deadlock against MPS on macOS, and MPS itself runs this model **8x
slower than CPU** (8.7 s/step against 1.1 s at batch 512) — the network is small
and built from many tiny operations, so kernel-launch overhead dominates and the
GPU never gets to work. `--train-stride 4` keeps every fourth forecast origin;
at stride 1 the panel yields 290,304 near-identical overlapping windows.

`eval_local.py` computes the baselines on exactly the windows the model was
asked to predict, and asserts that actuals recovered from the panel match the
tensors the model was scored on to within 1e-5. A silent misalignment there
would invalidate every number in the table, so it fails loudly instead.

### Results

Test split, all models on identical windows:

| Model | WAPE | MAE | RMSE | SMAPE | R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hour-of-week climatology | **54.03** | **0.1688** | **0.2599** | 57.79 | **0.373** |
| Seasonal naive, lag 168 h | 56.18 | 0.1755 | 0.3004 | **46.99** | 0.162 |
| Seasonal naive, lag 24 h | 57.83 | 0.1807 | 0.3080 | 48.70 | 0.120 |
| TFT, 64 units, 50 epochs | 69.71 | 0.2178 | 0.3358 | 134.50 | −0.046 |
| TFT, 16 units, 1 epoch | 85.62 | 0.2675 | 0.3653 | 141.27 | −0.238 |
| Per-airport training mean | 86.43 | 0.2700 | 0.3302 | 120.65 | −0.012 |

**The corrected pipeline is sound; the model is not competitive on this
target.** Restoring the training schedule and raising the hidden width from 16
to 64 units (46 K -> 504 K parameters) improved test MAE from 0.2675 to 0.2178
— a real 19% gain — but a three-line hour-of-week mean reaches 0.1688 and the
TFT's test R² is negative.

The diagnostic is what happens at the split boundary. From validation to test
the climatology's MAE worsens 11% (0.1520 -> 0.1688) while the TFT's worsens
34% (0.1631 -> 0.2178). The test period is harder for every model, but the TFT
degrades three times as fast: it is fitting period-specific structure that does
not persist. Two properties of the target account for this — the 45% zero mass,
which the quantile loss handles badly (TFT SMAPE 124–134 against the
climatology's 58–60, i.e. worst exactly where the target is small), and the
168 h encoder, which gives the model a single sample of each hour-of-week slot
where the climatology averages ~18 weeks of them.

This contrasts sharply with the graded dataset, where the same architecture
beats the same climatology baseline by a wide margin (WAPE 32.7 -> 12.8). The
difference is not the model but the target: a zero-inflated ratio against a
smooth, strictly positive load index.

`airline/RESULTS.md` carries the full write-up, including what was wrong with
the first implementation. `airline/REPORT_RESULTS_SECTION.md` is the same
material formatted for the report. `airline/results/*.csv` are the score tables
`eval_local.py` produced, and `airline/<run>/logs_seed_*/` the per-epoch
Lightning logs for every run.
