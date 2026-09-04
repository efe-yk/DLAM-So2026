## Results

All models are scored on identical forecast windows: every origin in the split,
thinned to one per day, giving **2,880 windows of 24 h** (96 airports × 30
origins). Window alignment is asserted in `eval_local.py` — actuals recovered
from the panel must match the tensors the model was scored on to within 1e-5.
This replaces the earlier protocol, which used `predict=True` and therefore kept
a single terminal 24 h window per airport, 96 windows in total.

WAPE is reported as a percentage; MAE, RMSE and R² are in the units of the
target, `delay_rate = delayed_flights / eligible_flights`.

### Test split (`time_idx ∈ [3672, 4320)`)

| Model | WAPE | MAE | RMSE | SMAPE | R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hour-of-week climatology | **54.03** | **0.1688** | **0.2599** | 57.79 | **0.373** |
| Seasonal naïve, lag 168 h | 56.18 | 0.1755 | 0.3004 | **46.99** | 0.162 |
| Seasonal naïve, lag 24 h | 57.83 | 0.1807 | 0.3080 | 48.70 | 0.120 |
| TFT, 64 units, 50 epochs | 69.71 | 0.2178 | 0.3358 | 134.50 | −0.046 |
| TFT, 16 units, 1 epoch | 85.62 | 0.2675 | 0.3653 | 141.27 | −0.238 |
| Per-airport training mean | 86.43 | 0.2700 | 0.3302 | 120.65 | −0.012 |

### Validation split (`time_idx ∈ [3024, 3672)`)

| Model | WAPE | MAE | RMSE | SMAPE | R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hour-of-week climatology | **57.13** | **0.1520** | **0.2352** | 60.37 | **0.398** |
| TFT, 64 units, 50 epochs | 61.32 | 0.1631 | 0.2626 | 124.60 | 0.249 |
| Seasonal naïve, lag 168 h | 63.33 | 0.1685 | 0.2944 | **49.24** | 0.056 |
| Seasonal naïve, lag 24 h | 65.18 | 0.1734 | 0.2986 | 52.02 | 0.029 |
| TFT, 16 units, 15 epochs | 72.52 | 0.1929 | 0.2817 | 129.88 | 0.136 |
| Per-airport training mean | 91.85 | 0.2443 | 0.2988 | 122.06 | 0.027 |

### Discussion

**Correcting the training schedule produced a large, real improvement.** The
previously reported figures came from checkpoints trained for a single epoch, a
limit hard-coded in the trainer that overrode the configured 50. Restoring the
full schedule and raising the hidden width from 16 to 64 units (46 K → 504 K
parameters) moves test MAE from 0.2675 to 0.2178, a 19 % reduction, and lifts
validation R² from 0.031 to 0.249.

**The previously reported MAE of 0.208 is not reproducible on the full split.**
Scored over all 2,880 test windows, the one-epoch ensemble's constituent model
reaches 0.2675 — statistically indistinguishable from predicting each airport's
own training mean (0.2700), with R² = −0.238. The difference between 0.208 and
0.2675 is a property of the evaluation, not of the model: 0.208 describes 96
airport-days rather than the test period.

**The trained model does not beat the classical baselines.** On validation it
overtakes both seasonal naïve forecasts but not the hour-of-week climatology
(61.32 vs 57.13 WAPE). On test it is behind every baseline and its R² is
negative.

**The failure is one of generalisation across the split boundary, and this is
the informative result.** From validation to test, the climatology's MAE
worsens by 11 % (0.1520 → 0.1688) while the TFT's worsens by 34 %
(0.1631 → 0.2178). The test period is harder for every method — mean
`delay_rate` rises from 0.273 to 0.320 — but the TFT degrades three times as
fast, which is the signature of fitting period-specific structure that does not
persist.

Two properties of the target account for most of this:

1. **Zero inflation.** 45 % of `delay_rate` values are exactly zero. The
   quantile loss handles this mass poorly: TFT SMAPE is 124–134 against the
   climatology's 58–60, i.e. the model is worst precisely where the target is
   smallest.
2. **A one-week memory.** With a 168 h encoder the model observes a single
   sample of each hour-of-week slot, whereas the climatology averages roughly
   18 weeks of them. Nothing in the feature set carries the long-run
   per-airport weekly profile — the seasonality inputs are generic
   `hour_sin`/`dow_sin` sinusoids — so each airport's profile had to be
   re-learned from one week of context.

This is the outcome anticipated in the project's own review notes: that if a
genuinely converged run did not close the gap, the limiting factor would be the
noisy ratio target rather than model width. Capacity was worth roughly 11 WAPE
points on validation and then stopped paying.

### Limitations

- The 50-epoch run reached its epoch limit with validation loss still
  decreasing; early stopping never triggered, so the schedule is not converged.
- Learning rate was reduced from 0.03 to 3e-3 alongside the capacity increase
  and could not be ablated independently: separate runs at 3e-3 and 1e-2
  produced bit-identical loss trajectories for the first 199 optimisation
  steps, so the Ranger21 schedule appears to be overriding the configured
  value. The learning-rate axis is therefore untested.
- Results are from a single seed. The earlier four-seed ensemble showed
  substantial seed variance (one seed at R² = −0.354), so single-seed figures
  should be read with that spread in mind.
- Checkpoint selection used one validation block. Given the observed
  degradation across the split boundary, a rolling-origin protocol would give a
  more honest model-selection signal.
