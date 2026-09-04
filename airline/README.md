# Additional dataset — US-wide airport delay panel

This directory is the second, self-chosen dataset required by the project. It
is independent of the graded operational-load task: `predict.py` and
`checkpoint.pt` in the archive root do not import anything from here.

## The dataset

Hourly on-time performance for the **96 busiest US airports**, 4,320 hourly
steps. The forecasting target is

    delay_rate = delayed_flights / eligible_flights

a bounded ratio in [0, 6] whose distribution is strongly zero-inflated: **45 %
of all observations are exactly zero**, and the median is 0.167. That property
drives most of the result below.

The panel is built by `us_wide_tft_feature_engineering.ipynb` into
`us_wide_tft_panel.csv` (96 series x 4,320 steps x 34 columns, 153 MB). The CSV
is not shipped — it exceeds GitHub's file-size limit — but
`data engineering/us_wide_tft_panel.zip` (6 MB) is, and `load_panel()` extracts
it automatically on first use.

Features: 12 cyclical calendar encodings, 7 holiday/boundary flags, 3 observed
flight-volume series, 5 static per-airport volume statistics, and a per-series
hour-of-week climatology (`add_climatology`) fitted on the training region only.

## Protocol

| | |
| --- | --- |
| encoder / horizon | 168 h -> 24 h |
| splits | train `[0, 3024)`, val `[3024, 3672)`, test `[3672, 4320)` |
| evaluation | every origin, thinned to one per day: **2,880 windows x 24 h** |
| model | Temporal Fusion Transformer, QuantileLoss q in {0.1, 0.5, 0.9} |

## Running it

```bash
# train (CPU; ~5 h for 50 epochs on an M1 Ultra)
python train_local.py --seeds 1 --epochs 50 --train-stride 4 \
  --device cpu --batch-size 512 --hidden-size 64 \
  --hidden-continuous-size 32 --lr 3e-3 --gradient-clip-val 1.0 \
  --out training_local_d64

# score a checkpoint against the classical baselines on identical windows
python eval_local.py \
  --checkpoint training_local_d64/checkpoints/seed_1/best.ckpt \
  --split test --csv results/tft_d64_50ep_test.csv
```

## Outputs shipped here

- `results/*.csv` — the score tables `eval_local.py` produced, one per
  (checkpoint, split).
- `logs/<run>/` — the per-epoch `metrics.csv` and `hparams.yaml` Lightning wrote
  for each training run.
- `RESULTS.md` — what was wrong with the first implementation, what was fixed,
  the full score tables, and the diagnosis.
- `REPORT_RESULTS_SECTION.md` — the same results written up for the report.

Runs: `training_local_d64` (reported, 50 epochs, 504 K parameters),
`training_local_d16` (inherited 46 K configuration, stopped at epoch 15),
`training` (the original 4-seed one-epoch run), `training_local_fast`
(higher learning rate), `training_local_d64_clim_lr3e3` (climatology feature).

## Headline result

On the test split, scored on identical windows:

| Model | WAPE | MAE | R² |
| --- | ---: | ---: | ---: |
| Hour-of-week climatology | **54.03** | **0.1688** | **0.373** |
| Seasonal naive, lag 168 h | 56.18 | 0.1755 | 0.162 |
| Seasonal naive, lag 24 h | 57.83 | 0.1807 | 0.120 |
| TFT, 64 units, 50 epochs | 69.71 | 0.2178 | −0.046 |
| TFT, 16 units, 1 epoch | 85.62 | 0.2675 | −0.238 |
| Per-airport training mean | 86.43 | 0.2700 | −0.012 |

**The corrected pipeline is sound; the model is not competitive on this target.**
Restoring the training schedule and raising capacity improved test MAE from
0.2675 to 0.2178, but a three-line hour-of-week mean reaches 0.1688 and the
TFT's test R² is negative. The model also degrades three times faster than the
climatology across the validation/test boundary (34 % vs 11 % MAE), i.e. it
fits period-specific structure that does not persist.

This contrasts with the graded dataset, where the same architecture beats the
same climatology baseline by a wide margin (WAPE 32.7 -> 12.8). The difference
is the target: a zero-inflated ratio with 45 % exact zeros, against a smooth
strictly-positive load index. Section 5 of `RESULTS.md` develops this.
