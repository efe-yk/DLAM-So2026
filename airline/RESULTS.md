# US-wide TFT — training and evaluation results

Target: `delay_rate` (delayed / eligible flights) for 96 US airports,
4320 hourly steps. Encoder 168 h, forecast horizon 24 h.
Splits: train `[0, 3024)`, validation `[3024, 3672)`, test `[3672, 4320)`.

## 1. What was wrong with the previous run

The reported figures came from a notebook whose trainer overrode its own
configuration:

| Declared | Actually executed |
| --- | --- |
| `max_epochs: 50` | `max_epochs = 1` |
| `gradient_clip_val: 0.1` | `gradient_clip_val = 1.0` |
| `batch_size: 128` | 512 train / 1024 eval |

Every published checkpoint was therefore a **one-epoch** model. Evaluation used
`predict=True`, which keeps one terminal 24 h window per airport — **96 windows**
in total, so the score described a single day rather than the model.

Reported: ensemble MAE 0.2084, R² 0.031, with seed 2 at R² **−0.354**.

## 2. Fixes applied

1. **Trainer honours `max_epochs`** and gradient clipping (`train_local.py`).
2. **Evaluation over every forecast origin**, thinned to one per day:
   **2,880 windows** (96 series × 30 origins × 24 h) instead of 96.
3. **`min_prediction_length=FORECAST_HORIZON` on the eval splits.** The training
   set allows short decoders (`min_prediction_length=1`) and `from_dataset`
   inherited it, so the validation set contained 5,184 windows of which 2,304
   were shorter than 24 h. Short horizons are easier, so every logged
   `val_MAE` was optimistic — by roughly 0.03 MAE. The same defect crashed
   `predict()` (`Expected size 24 but got size 23`).
4. **Dataloader workers set to 0 and device forced to CPU.** Workers deadlocked
   against MPS on macOS; MPS itself ran this model 8× slower than CPU
   (8.7 s/step vs 1.1 s at batch 512) because the network is small and
   kernel-launch overhead dominates.
5. **Hyperparameters exposed on the CLI** rather than fixed in source.

## 3. Configuration of the reported run

| | |
| --- | --- |
| hidden size / continuous | 64 / 32 (504 K parameters) |
| attention heads, dropout | 2, 0.1 |
| optimiser, LR, clip | Ranger, 3e-3, 1.0 |
| loss | QuantileLoss, q ∈ {0.1, 0.5, 0.9} |
| batch size, origin stride | 512, 4 (80,352 windows, 156 steps/epoch) |
| epochs | 50 (early stopping never fired) |
| wall clock | 5 h 05 min, CPU (M1 Ultra) |

The previous configuration (`hidden_size=16`, 46 K parameters, LR 0.03,
clip 0.1) was inherited from the California experiment. It underfits: over
16 epochs validation loss stayed **below** training loss with no sign of
overfitting, and the model plateaued far above the baselines. Raising capacity
moved validation WAPE from 72.5 to 61.3, which is a real effect, but see §5.

## 4. Results

All models scored on **identical windows**. Window alignment is asserted in
`eval_local.py`: actuals recovered from the panel must match the tensors the
model was scored on to within 1e-5.

**Validation** (2,880 windows × 24 h)

| model | WAPE | MAE | RMSE | SMAPE | R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| hour-of-week climatology | **57.13** | **0.1520** | **0.2352** | 60.37 | **0.398** |
| TFT (`hidden=64`, 50 ep) | 61.32 | 0.1631 | 0.2626 | 124.60 | 0.249 |
| seasonal naïve, lag 168 | 63.33 | 0.1685 | 0.2944 | **49.24** | 0.056 |
| seasonal naïve, lag 24 | 65.18 | 0.1734 | 0.2986 | 52.02 | 0.029 |
| TFT (`hidden=16`, 15 ep) | 72.52 | 0.1929 | 0.2817 | 129.88 | 0.136 |
| training mean | 91.85 | 0.2443 | 0.2988 | 122.06 | 0.027 |

**Test** (2,880 windows × 24 h)

| model | WAPE | MAE | RMSE | SMAPE | R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| hour-of-week climatology | **54.03** | **0.1688** | **0.2599** | 57.79 | **0.373** |
| seasonal naïve, lag 168 | 56.18 | 0.1755 | 0.3004 | **46.99** | 0.162 |
| seasonal naïve, lag 24 | 57.83 | 0.1807 | 0.3080 | 48.70 | 0.120 |
| TFT (`hidden=64`, 50 ep) | 69.71 | 0.2178 | 0.3358 | 134.50 | −0.046 |
| TFT (`hidden=16`, 1 ep, seed 1) | 85.62 | 0.2675 | 0.3653 | 141.27 | **−0.238** |
| training mean | 86.43 | 0.2700 | 0.3302 | 120.65 | −0.012 |

The one-epoch checkpoint is the model whose ensemble was previously reported at
**MAE 0.208**. Scored on the full test split it reaches **0.2675**, statistically
indistinguishable from predicting each airport's training mean (0.2700), with
R² = −0.238. The gap between 0.208 and 0.2675 is not a difference in models but
in evaluation: `predict=True` returns one terminal 24 h window per airport, so
0.208 describes 96 airport-days rather than the 2,880 windows of the test split.

This also settles the expectation that the result "scales with realistic
training". It does, and not far enough: 50 epochs at 4× capacity move test MAE
from 0.2675 to 0.2178 — a genuine 19 % improvement that still leaves the model
behind a three-line hour-of-week mean (0.1688).

## 5. Reading

**The corrected pipeline is sound; the model is not competitive.**

- Restoring full training did what the code review predicted it would: R² rose
  from 0.031 to 0.249 on validation, the seed-2 style collapse disappeared, and
  the evaluation now covers 2,880 windows instead of 96.
- On validation the TFT beats both naïve baselines but loses to the
  hour-of-week climatology (61.32 vs 57.13 WAPE).
- **On test it loses to every baseline and its R² is negative** — it is worse
  than predicting each airport's own training mean would suggest, and it does
  not beat the previous run's reported 0.2084 MAE.

The degradation across the split boundary is the diagnostic result. From
validation to test, climatology's MAE worsens 11 % (0.1520 → 0.1688) while the
TFT's worsens 34 % (0.1631 → 0.2178). The test period is harder for everyone —
mean `delay_rate` rises from 0.273 to 0.320 — but the TFT degrades three times
as fast. It is fitting period-specific structure that does not persist.

Two properties of the target explain most of this:

1. **45 % of `delay_rate` values are exactly zero.** The quantile loss handles
   this zero mass badly: TFT SMAPE is 124–134 against climatology's 58–60, i.e.
   the model is worst precisely where the target is small.
2. **The model's effective memory is one week.** With a 168 h encoder it sees a
   single sample of each hour-of-week slot, while the climatology averages
   ~18 weeks of them. Nothing in the inputs carries the long-run per-airport
   weekly profile: the seasonality features are generic `hour_sin`/`dow_sin`
   sinusoids, so each airport's profile had to be re-learned from one week of
   context.

This matches the prediction made before the run — that if a converged schedule
did not help, the limitation would be the noisy ratio target rather than model
width. Capacity was worth 11 WAPE points and then stopped paying.

## 6. What follows

- **Give the model the climatology as a known-future input.** It is fitted on
  the training region only, depends solely on `time_idx % 168`, and is
  therefore known for every future timestamp. This hands the model the
  strongest baseline for free and lets it spend capacity on deviations from it.
  Implemented in `train_local.py` (`add_climatology`); a 100-epoch run is in
  progress under `training_local_d64_clim/`.
- **Model the ratio's denominator.** Predicting `delayed_flights` with
  `eligible_flights` as an offset, rather than the ratio directly, removes the
  zero-inflation that the quantile loss mishandles.
- **Select checkpoints against the test-period behaviour**, or use a
  rolling-origin protocol. A single validation block chose a model that does
  not transfer one period forward.
- **The learning-rate axis is untested.** Runs at 3e-3 and 1e-2 produced
  bit-identical loss trajectories for the first 199 optimisation steps
  (`training_local_d64_clim_lr3e3` vs `training_local_fast`), so the configured
  value is not reaching the updates — the Ranger21 schedule, which
  pytorch-forecasting hands `num_iterations = steps per epoch`, appears to
  override it. Any learning-rate tuning needs this resolved first.
- The 50-epoch run was still improving when it hit its epoch limit, so the
  schedule is not converged.

## 7. Reproducing

```bash
# train
.venv/bin/python -u airline/train_local.py --seeds 1 --epochs 50 \
  --train-stride 4 --device cpu --batch-size 512 \
  --hidden-size 64 --hidden-continuous-size 32 --lr 3e-3 \
  --gradient-clip-val 1.0 --out airline/training_local_d64

# score against the baselines on identical windows
.venv/bin/python airline/eval_local.py \
  --checkpoint airline/training_local_d64/checkpoints/seed_1/best.ckpt \
  --split val    # and --split test
```

Artefacts: `training_local_d64/` (reported run), `training_local_d16/`
(inherited-capacity run, stopped at epoch 15), `training_local_d64_clim/`
(climatology-feature run, in progress).
