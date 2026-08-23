# Experiment log

Chronological record of every experiment, including the ones that failed.
Feeds the report's Experiments section directly.

**Protocol**: rolling-origin holdout, the last 3 non-overlapping 336h blocks of
`train.csv` (starts 3312 / 3648 / 3984), training on the preceding 3312 steps.
96,768 evaluation points. WAPE as a ratio — multiply by 100 for leaderboard scale.

**Measured noise** (needed to judge every result below):

| Source | std | Applies to |
| --- | ---: | --- |
| Block-to-block | 0.0089 | absolute score on an unseen window (SE of 3-block mean ~0.005) |
| Seed-to-seed | 0.0016 | comparing two configs on the *same* blocks (diff SE ~0.0023) |

Two configs differing by less than ~0.005 are not distinguishable.

---

## 1. Baselines (2026-08-22)

`scripts/eval_baselines.py --val-windows 3`

| Model | WAPE | MAE | RMSE | MAPE% | sMAPE% |
| --- | ---: | ---: | ---: | ---: | ---: |
| naive_last_value | 0.5471 | 5.774 | 7.539 | 64.25 | 63.48 |
| lag168_repeat | 0.4792 | 5.057 | 6.579 | 63.44 | 53.35 |
| lag24_repeat | 0.4634 | 4.891 | 6.433 | 62.90 | 50.85 |
| how_mean_8w | 0.3358 | 3.545 | 4.754 | 47.11 | 36.98 |
| **seasonal_mean** | **0.3269** | 3.450 | 4.651 | 46.01 | 36.06 |

Official course baseline (hidden validation window): **WAPE 48.0977**, MAE 5.2945
— matches our `lag168_repeat` profile, confirming the internal holdout tracks
the hidden window.

## 2. Linear reference (2026-08-22)

`scripts/linear_reference.py` — per-series ridge on the *same 31 features* the TFT sees.

| alpha | WAPE |
| ---: | ---: |
| 1 | 0.1680 |
| 10 | 0.1675 |
| **100** | **0.1665** |
| 1000 | 0.1830 |

**Key result**: a linear model halves the climatology error (0.327 -> 0.167).
The known-future covariates, not the calendar, carry the signal.

## 3. TFT v1 — first working model (2026-08-22)

Single-block holdout (fit 3984). d=64, enc=336, dropout 0.1, lr 1e-3, stride 16.

| epoch | val WAPE | val_gap |
| ---: | ---: | ---: |
| 1 | 0.1528 | 0.1533 |
| 2 | 0.1368 | 0.1376 |
| **3** | **0.1278** | 0.1281 |
| 4 | 0.1286 | 0.1289 |
| 5 | 0.1281 | 0.1285 |
| 6 | 0.1293 | 0.1300 |

Train loss fell 2.04 -> 1.06 while holdout stalled: overfitting after epoch 3.
`val` ~= `val_gap` throughout, so the 336h label blackout costs nothing.

**Uploaded to leaderboard** -> WAPE **13.41** (predicted 12.78, error +0.63).
Calibration confirmed: the internal holdout is a reliable proxy.

| Metric | Ours | Official baseline | Improvement |
| --- | ---: | ---: | ---: |
| WAPE | 13.411 | 48.098 | 72.1% |
| MAE | 1.476 | 5.294 | 72.1% |
| RMSE | 2.596 | 6.972 | 62.8% |
| sMAPE | 14.758 | 52.709 | 72.0% |

## 4. Protocol correction (2026-08-22)

Single-block selection was too noisy — overlapping windows share nearly all
targets, so ~6 months of hourly data holds only ~12 independent 2-week windows.
Switched to 3-block rolling origin and rescored all baselines on it.

## 5. Hyperparameter sweep (2026-08-22)

`scripts/sweep.sh`, 5 epochs each, 3-block protocol.

| Run | WAPE | Varied |
| --- | ---: | --- |
| sw_zscore | **0.1346** | zscore, lr 1e-3 |
| sw_lr2e3 | 0.1365 | lr 2e-3 |
| sw_clim | 0.1377 | clim_residual |
| sw_lr3e4 | 0.1388 | lr 3e-4 |
| sw_seed4567 | 0.1389 | seed |
| sw_d128 | 0.1392 | d=128 (6.8M params) |
| sw_seed2345 | 0.1403 | seed |
| sw_seed3456 | 0.1415 | seed |
| sw_d32 | 0.1416 | d=32 (0.5M params) |

**Negative results** (all inside the noise band):
- Target parametrisation (zscore vs climatology-residual): 0.003 — no effect.
  The climatology was already an input feature, so moving it to an output
  offset changes where it is applied, not the information available.
- Learning rate across 6.7x (3e-4 .. 2e-3): 0.002 — no effect.
- Dropout 0.1 vs 0.2: 0.001 — no effect.

**Positive result**: capacity. d=32 underfits (converges slowly to a worse
plateau); d=64 and d=128 peak within 1-2 epochs then degrade. d=64 is the
sweet spot; 4x more parameters buys nothing.

## 6. Ensembling (2026-08-22)

`scripts/ensemble_eval.py`

| Ensemble | Members | WAPE | vs best single | Error corr |
| --- | ---: | ---: | ---: | ---: |
| 4 seeds, same mode | 4 | 0.1336 | +3.02% | 0.886 |
| 5 models, mixed modes | 5 | 0.1323 | +1.70% | 0.893 |

Mixing parametrisations did **not** decorrelate errors (0.886 -> 0.893). The
two modes learn essentially the same function. Same-architecture ensembling
caps out at 3-5% because ~89% of the error is shared across members.

**Implication**: further ensemble gain requires genuinely different
architectures — which is what the exposé already promised (LSTM, GBM).

### 6b. Ensemble size, and why four members

Averaged over all subsets of the four seeds:

| n | WAPE | best–worst spread | gain |
| ---: | ---: | --- | ---: |
| 1 | 0.1396 | 0.1377 – 0.1415 (0.0038) | — |
| 2 | 0.1357 | 0.1343 – 0.1368 (0.0025) | 2.80% |
| 3 | 0.1343 | 0.1334 – 0.1350 (0.0016) | 3.81% |
| 4 | 0.1336 | single combination (0.0000) | 4.33% |

**Gains predicted from the measured correlation.** For the mean of `n` equally
correlated predictors, error scales as `sqrt(rho + (1-rho)/n)`. With the
measured `rho = 0.886`:

| n | predicted | observed |
| ---: | ---: | ---: |
| 2 | 2.89% | 2.80% |
| 3 | 3.88% | 3.81% |
| 4 | 4.37% | 4.33% |

Agreement within 0.1 pp at every size — the gain is explained, not just
observed. The same formula gives the ceiling: as `n -> inf` the bound is
`sqrt(0.886) = 0.941`, i.e. **5.87% maximum** from TFT seeds alone. Beyond four
members the marginal gain (0.52 pp and halving) does not justify the compute.

**Why not a single model.** Picking the best-scoring seed is itself a
selection over 4 noisy measurements, carrying an optimistic bias of about
`0.0016*sqrt(2*ln 4) = 0.0027`; the honest expectation for one model is the
seed *mean*, 0.1396, not the observed best of 0.1377. The ensemble's 0.1336
involves no such selection. Ensembling also collapses outcome variance: with
one model the result swings over 0.0038 depending on the seed, with four there
is nothing left to chance.

## 7. Bugs caught before they shipped

- `target_mode` was not propagated into `predict_validation.py` /
  `make_submission.py`, so a `clim_residual` model would have had its encoder
  target history rescaled as `zscore` at inference. Silent, no error raised.
- Rare negative predictions (15 / 96,768). No measurable metric effect, but
  clamped at 0 since the load index is strictly positive.
- **`src/dlam/models.py` and `lstm.py` were missing from the submission
  archive** after the architecture registry was introduced. The archive
  imported them but did not ship them, so it crashed with `ModuleNotFoundError`
  — only inside a clean sandbox, never when run from the repo. Caught by the
  isolated grading rehearsal; would have failed private evaluation outright.
- **Gap interpolation differed between training and inference.** At inference
  the featuriser saw only the 336-row forecast frame, so missing values in its
  first hours had nothing earlier to interpolate from and fell back to edge
  values. Fixed by carrying the un-imputed context block in the bundle and
  interpolating across the join; the two paths now agree to 0.000000.
  **Measured accuracy benefit: none** (holdout WAPE 0.12296 either way). It
  shifts ~24 of 336 steps by ~0.0002 on predictions of ~10, which WAPE cannot
  see. Kept as correctness hygiene and as insurance if the private test window
  starts with more missing values, but it is not a score improvement — and it
  rules out interpolation as the source of the +0.60 calibration offset, which
  is therefore genuinely the window difference.
- The bundled encoder context is **positioned for a specific window**. Built
  for `test`, it ends at the last validation hour with no labels; a
  verification build (`--target-window validation`) ends at the last training
  hour with labels. Rehearsing with the wrong one produced predictions off by
  up to 10.2 — the encoder and decoder were covering the same window.

## 8. LSTM added as second architecture (2026-08-22)

`src/dlam/lstm.py` — bidirectional encoder over history, unidirectional decoder
over known-future covariates, static embedding conditioning. No variable
selection and no attention, which is exactly what makes it a useful contrast
with the TFT.

All entry points now load through `src/dlam/models.py` (`--arch tft|lstm`), and
checkpoints record their own `arch` so bundles round-trip correctly.

Serves two exposé commitments at once: the promised LSTM baseline, and a
structurally different ensemble member to break the 0.886 error correlation
that capped seed ensembling.

## 9. Final models — more data (2026-08-22, in progress)

Selection is finished, so the finals give back two holdout blocks and train on
**3984 steps** (+20% over the sweep's 3312). One block is still held out so
early stopping measures the epoch rather than transferring an epoch count
across dataset sizes.

Config: `arch=tft, d=64, enc=336, dec=336, lr 1e-3, dropout 0.1, stride 8`,
4 seeds.

| Run | WAPE | Best epoch |
| --- | ---: | ---: |
| final_s1234 | 0.1269 | 2 |
| final_s2345 | 0.1290 | 2 |
| final_s3456 | 0.1266 | 2 |
| final_s4567 | **0.1260** | 3 |
| mean +- std | 0.1271 +- 0.0012 | |
| **4-seed ensemble** | **0.1230** | |

Every seed peaks at **epoch 2**, whereas the sweep (3312 steps) peaked at
epoch 1. More data shifts the optimum later, which is exactly why the epoch
was measured on a held-out block rather than copied from the sweep.

`val_gap` continues to track `val` within ~0.0003, so the 336h label blackout
that the private test window imposes still costs essentially nothing.

### Where the accuracy came from

| Stage | WAPE | Source of the gain |
| --- | ---: | --- |
| Official baseline (`lag168_repeat`) | 0.4810 | — |
| `seasonal_mean` | 0.3269 | hour-of-week climatology |
| ridge on 31 features | 0.1665 | known-future covariates |
| GBM (per-timestep features) | 0.1539 | non-linearity |
| TFT single, 3312 steps | 0.1346 | sequence model |
| TFT single, 3984 steps | 0.1271 | **+20% training data** |
| **TFT 4-seed ensemble** | **0.1230** | **variance reduction** |

Only two things moved the needle after the architecture was in place: **more
data** (0.1346 -> 0.1271) and **ensembling** (0.1271 -> 0.1230, matching the
4.3% the correlation predicted). The entire hyperparameter sweep contributed
nothing outside the noise band.

### Leaderboard confirmation — `44-v2-ens4`

Uploaded the 4-seed ensemble. Second and final calibration check.

| Metric | v2 ensemble | Baseline | Improvement |
| --- | ---: | ---: | ---: |
| MAE | 1.4201 | 5.2945 | 73.2% |
| MSE | 6.7129 | 48.6110 | 86.2% |
| RMSE | 2.5909 | 6.9722 | 62.8% |
| MAPE | 14.4738 | 61.3510 | 76.4% |
| sMAPE | 13.9829 | 52.7087 | 73.5% |
| **WAPE** | **12.9006** | 48.0977 | **73.2%** |

**The calibration offset is stable across submissions:**

| Submission | internal | leaderboard | offset |
| --- | ---: | ---: | ---: |
| v1 (single TFT) | 12.78 | 13.411 | +0.63 |
| v2 (4-seed ensemble) | 12.30 | 12.901 | +0.60 |

The relative improvement transferred almost exactly: **3.76% predicted
internally, 3.81% realised**. Two consequences:

1. Leaderboard scores can now be predicted locally as `internal + ~0.6`, so
   every remaining decision (LSTM inclusion, blend weights, packaging) can be
   made without another upload.
2. The sweep's selection bias did **not** corrupt the estimates — the offset
   did not grow between the two submissions despite ~50 configurations having
   been evaluated against the holdout in between. This is the payoff for never
   tuning against the leaderboard.

**The data effect is real**: 0.1346 -> 0.1269 is 0.0077, more than 3x the
seed-difference noise (0.0023). For contrast, the *entire* hyperparameter
sweep moved nothing outside the noise band. More data beat all tuning combined.

## 10. Gradient boosting (2026-08-22)

`scripts/gbm_model.py` — scikit-learn `HistGradientBoostingRegressor`, absolute
error loss (matching WAPE), 300 iterations, 31 features + series id, fitted in
31s. LightGBM was tried first but needs OpenMP as a system library, which would
put the private-evaluation run at risk; the sklearn implementation is the same
algorithm family with no such dependency.

Because every covariate is known for the forecast window, each timestep is
predicted independently — no recursion over the horizon.

| Model | WAPE | MAE | sMAPE% |
| --- | ---: | ---: | ---: |
| ridge | 0.1665 | 1.757 | 18.98 |
| GBM, per-timestep features | 0.1539 | 1.643 | 17.10 |
| GBM + covariate windows | 0.1460 | 1.560 | 16.15 |
| **GBM + covariate windows + cross-series** (shipped) | **0.1414** | 1.511 | 15.40 |
| TFT (4-seed) | 0.1230 | 1.313 | 13.63 |

### Improving the GBM — five attempts, one worked

| Change | WAPE |
| --- | ---: |
| baseline (per-timestep features only) | 0.1539 |
| predict climatology residual | 0.1628 (worse) |
| target lags 672 / 840 / 1008 | 0.1544 |
| target lags 336 / 504 / 672 | 0.1547 |
| 800 iterations, lr 0.03 | 0.1544 |
| **centred covariate windows 3 / 6 / 12 / 24 h** | **0.1460** |
| + windows out to 168 h, deeper trees, more iterations | 0.1469 – 0.1504 (worse) |
| + cross-series aggregates (section 13) | **0.1414** |

Target lags were the obvious idea and did nothing — consistent with the ACF,
where the target correlates only 0.255 at a 336 h lag. The diagnosis that
worked was different: the GBM sees **one timestep at a time**, while the
sequence models see how the covariates *move*. Adding centred rolling means of
the six strongest covariates recovered 5.1%.

Centred windows are legitimate here precisely because every covariate is known
for the whole forecast window, so a window spanning `t±k` uses no unavailable
information — it is exactly the local context the TFT decoder gets for free.

As with the neural models, more capacity then hurt: 800 iterations and 127-leaf
trees both degraded the score.

Since the GBM was clearly overfitting, the opposite direction was swept too.
sklearn's histogram booster has no DART, so `max_features` is the nearest
analogue to dropout:

| Regularisation | WAPE |
| --- | ---: |
| reference (l2=1, min_samples_leaf=40) | 0.1460 |
| l2 = 10 | 0.1468 |
| l2 = 100 | 0.1468 |
| min_samples_leaf = 200 | 0.1458 |
| max_leaf_nodes = 31 | 0.1475 |
| max_features = 0.7 | 0.1465 |
| max_features = 0.5 | 0.1459 |

Spread 0.0017 — entirely inside the noise band. **Hyperparameter search has now
failed to produce a significant result in three different model families**
(TFT, LSTM, GBM), while a 20% increase in training data alone was worth 0.0077.
Together with the linear reference, the ~500-step saturation and the flat
capacity curve, this is the fourth independent line of evidence that the
binding constraint is the number of independent patterns in the data, not
model configuration.

### Blending TFT with GBM — rejected here, revisited in section 15

| Blend (with the improved GBM) | WAPE |
| --- | ---: |
| TFT voice alone | 0.1230 |
| equal weights | 0.1274 (**worse**) |
| fitted weights (TFT 0.88 / GBM 0.12) | 0.1223 (+0.57%) |

Improving the GBM by 5.1% raised its optimal blend weight from 0.09 to 0.12
and its contribution from 0.24% to 0.57% — still a quarter of the noise band.
With `rho = 0.745`, a blend gain above ~2% would need the GBM within roughly
5–8% of the TFT; it remains 18.7% behind.

**TFT–GBM error correlation is 0.738**, well below the 0.886 between TFT seeds
— the architectures genuinely do make different mistakes. But diversity alone
is not enough: GBM is 24% less accurate, so an equal blend actively hurts, and
the optimal weight collapses to 0.09. The resulting 0.24% gain is far inside
the ±0.0023 noise band, and the weights were themselves selected over ~121
combinations on the same holdout, so even that is optimistically biased.

**Decision at this point: GBM is excluded and reported as a baseline.** The
lesson generalises — an ensemble member needs *both* decorrelated errors *and*
comparable accuracy. GBM has the first, not the second. This also calibrates
the bar for the LSTM: being different is not sufficient, it must also be close
to the TFT in accuracy to contribute.

> **Superseded in section 15.** Two later changes reversed this: cross-series
> features lifted the GBM to 0.1414, and the leaderboard showed its real
> contribution to be about twice what the holdout predicted (0.095 rather than
> 0.05). The GBM ships in the final submission at weight 0.12. The reasoning
> above was right for the evidence available at the time — it is left in place
> rather than rewritten, since the reversal is itself the finding: a component
> can be correctly rejected and then correctly re-admitted once the model it
> blends with changes.

## 11. LSTM — as a baseline, and as a rejected ensemble member (2026-08-22)

Trained on the same protocol, split and features as the final TFTs, so the
comparison isolates the architecture rather than the data. `d=128`, 2 layers,
bidirectional encoder, 6 epochs, seeds 1234 / 2345 / 3456.

### As a baseline

Both architectures are reported the same way — mean +- std over seeds, never a
single lucky run, since selecting the best seed is itself a biased choice:

| Architecture | Single model | Seed ensemble |
| --- | ---: | ---: |
| Bi-LSTM | 0.1367 +- 0.0036 (n=3) | 0.1330 |
| TFT | **0.1271 +- 0.0013** (n=4) | **0.1230** |
| Difference | +7.6% | +8.1% |

The gap is 0.0096, roughly 2.5x the seed-difference noise of 0.0038, so it is
a real effect rather than sampling variation.

**What that gap measures.** The LSTM receives identical inputs and an
identical encoder/decoder structure; it lacks exactly two things — the
variable selection networks and the interpretable attention layer. The ~8%
difference is therefore an estimate of what those two TFT components are worth
on this data, which is a more informative baseline than a generic RNN
comparison would be.

The LSTM is also noticeably less stable across seeds (std 0.0036 vs 0.0013),
consistent with its lack of the per-sample feature gating that damps the TFT's
sensitivity to initialisation.

### As an ensemble member

| Model | WAPE | vs TFT voice |
| --- | ---: | ---: |
| TFT voice (4 seeds) | 0.1230 | — |
| LSTM (single) | 0.1353 | 6% worse |

| Blend | WAPE |
| --- | ---: |
| TFT voice alone | 0.1230 |
| equal weights | 0.1258 (**worse**) |
| fitted weights (TFT 0.93 / LSTM 0.07) | 0.1229 (+0.08%) |

**TFT–LSTM error correlation is 0.905.** (Not directly comparable to the 0.886
between individual TFT seeds: averaging four seeds strips their individual
noise, leaving mostly systematic error, which correlates more strongly with
any other model sharing it. The practical conclusion is unaffected.)

### Why both alternative architectures failed — complementary reasons

| Model | Correlation | Accuracy vs TFT | Verdict *at this point* |
| --- | ---: | ---: | --- |
| GBM | **0.738** (good) | 24% worse (bad) | different but too weak |
| LSTM | 0.905 (bad) | 6% worse (good) | strong but too similar |

(The GBM verdict was later reversed — see section 15. The LSTM's was not: its
0.905 correlation is the binding problem, and no amount of extra accuracy
would fix it.)

An ensemble member must satisfy **both** conditions; neither candidate did.
GBM's optimal weight collapsed to 0.09, the LSTM's to 0.07 — in both cases the
blend is telling us it barely wants to listen. This also explains why a
TCN/TFT/Chronos ensemble works elsewhere on this leaderboard: a pretrained
tokenising model like Chronos is far enough from a TFT to decorrelate while
still being accurate.

### Final three-architecture blend — all candidates rejected

With every architecture seed-ensembled and weights fitted on a 0.05 grid:

| Voice | Members | WAPE |
| --- | ---: | ---: |
| TFT | 4 | **0.1230** |
| LSTM | 3 | 0.1330 |
| GBM | 1 | 0.1460 |

| Pair | Error correlation | Ceiling for an infinite blend |
| --- | ---: | ---: |
| TFT vs LSTM | 0.917 | 4.2% |
| TFT vs GBM | 0.741 | 13.9% |
| LSTM vs GBM | 0.732 | 14.4% |

| Blend | WAPE |
| --- | ---: |
| TFT voice alone | 0.1230 |
| equal weights | 0.1270 (**worse**) |
| fitted weights (0.86 / 0.07 / 0.07) | 0.1226 (+0.33%) |

The best achievable three-architecture blend beats the TFT ensemble by 0.33%,
roughly a tenth of the noise band, and its weights were selected over ~1300
combinations on the same holdout — so the true gain is likely zero.

Note that seed-ensembling the LSTM *raised* its correlation with the TFT
(0.905 for a single LSTM, 0.917 for three). Averaging strips each model's
private noise and leaves the systematic error, which the two neural
architectures largely share. Different names, similar function.

**Final model at this point: the 4-seed TFT ensemble.** LSTM and GBM are
reported as baselines, satisfying the exposé's commitments. (The GBM was
re-admitted later — see section 15 — once cross-series features narrowed the
accuracy gap. The LSTM was not.)

## 12. Final submission archive (2026-08-22)

`scripts/make_submission.py --runs final_s1234 final_s2345 final_s3456
final_s4567 --target-window test --model-name 44-v2-ens4`

28.6 MB: `predict.py`, `requirements.txt`, `checkpoint.pt` (4 member state
dicts + preprocessor + encoder context), `src/dlam/` (6 modules).

**End-to-end verification.** A validation-positioned build was rehearsed in an
isolated directory, CPU-only, given only the files the harness provides, and
compared against the CSV that scored 12.90 on the leaderboard:

| Check | Result |
| --- | --- |
| Bit-identical predictions | 51.7% of 32,256 points |
| Mean absolute difference | 0.000156 (**0.0015%** of the mean prediction) |
| Points differing by >0.05 | 24 |
| Location of the difference | 70.9% within the first 24 steps |

The residual difference is fully explained and benign: gap interpolation at
inference sees only the 336-row forecast frame, so missing values near its
start cannot interpolate backwards into training history, whereas the
repo-side path had the whole panel available. At 0.0015% it is invisible
against the leaderboard's four-decimal reporting.

The shipped archive is the `--target-window test` build, re-verified to run
CPU-only and emit 32,256 valid rows with no NaNs and no negatives.

### Input validation

Private evaluation runs unattended on data we never see, so `predict.py`
checks every assumption the bundle makes and fails loudly rather than
returning quietly wrong numbers:

| Malformed input | Behaviour |
| --- | --- |
| Missing covariate column | `ValueError: missing required covariates: [...]` |
| Unknown / renamed series | `ValueError` naming both the unknown and the absent ids |
| Ragged forecast index | `ValueError` reporting the row-count range |
| Unexpected gap before the window | prints the actual offset and continues |

The gap check earned its place immediately: rehearsing a test-positioned
bundle against validation data now reports `forecast starts -335h after the
bundled context ends`, which is precisely the misalignment that had produced
predictions off by up to 10.2 before the check existed.

## 13. Cross-series features — the largest single gain (2026-08-23)

Until now every series was modelled in isolation: nothing told a unit what the
rest of the system was doing at the same hour. Eight aggregates were added —
the system-wide mean and the zone-level mean of the four strongest covariates
(`queue_pressure`, `network_pressure`, `workload_intensity`, `shock_risk`),
taking the feature count from 31 to 39.

Zones are recovered from `zone_sin`/`zone_cos` and come out perfectly regular:
**8 zones of exactly 12 series**, which suggests the generating process really
does group the units.

Legitimate at inference because every covariate is supplied for the whole
forecast window, so the aggregate at time `t` uses only values known at `t`.
No target is involved.

| Model | WAPE |
| --- | ---: |
| baseline single (mean of 4 seeds) | 0.1271 |
| cross-series single (mean of 4 seeds) | 0.1244 |
| baseline 4-seed ensemble | 0.1230 |
| **cross-series 4-seed ensemble** | **0.1190** |

**+3.3% on the ensemble** — more than the entire hyperparameter search produced
across three model families. Screened first on the GBM, where it was worth 3.2%
(0.1460 -> 0.1414) at 30 s per test rather than 17 min.

### Was the 5-epoch budget too short?

Cross-series best epochs came out erratic (1, 4, 5, 1) against the baseline's
consistent (2, 2, 2, 3), which looked like undertraining. The curves say
otherwise:

| Seed | curve | best |
| --- | --- | ---: |
| 1234 | 0.1232 0.1237 0.1240 | epoch 1 |
| 4567 | 0.1263 0.1278 0.1294 0.1284 0.1289 | epoch 1 |
| 2345 | 0.1347 0.1256 0.1251 0.1247 0.1257 | epoch 4 |
| 3456 | 0.1324 0.1255 0.1257 0.1240 0.1234 | epoch 5 |

Two seeds start at their best and decay; two start poorly and recover. All
four land in the same band (0.1232–0.1263) regardless of path. Under-training
would show monotone improvement across seeds and a consistently late optimum;
instead the *destination* is stable and only the *route* varies. It is
initialisation luck, not epoch budget — another argument for ensembling, since
averaging removes the epoch-selection lottery as well.

### What did not help

| Idea | Result |
| --- | ---: |
| Deviation features (own − system, own − zone) | 0.1414 -> 0.1415, nothing |
| Blending in the 4 baseline TFTs (8 models) | 0.1191 vs 0.1190, nothing |
| Cross-series ensemble + GBM (0.88 / 0.12) | 0.1185 (+0.42%, inside noise) |

Deviations add no information — both terms are already inputs and the
difference is a linear combination either model can form. Cross-series worked
because it supplied genuinely *new* information: what the other 95 series are
doing. Mixing the weaker baseline models in merely dilutes.

## 14. A bug class that recurred three times

Each time a feature knob was added, the consumers kept building panels without
it, so a model trained one way was fed data prepared another way:

| Knob | Symptom |
| --- | --- |
| `target_mode` | silent — encoder history rescaled, no error |
| `cross_series` | loud — `RuntimeError: tensor a (31) vs b (39)` |
| `prefix_raw` | silent — dead code, nothing ever passed it |

The `cross_series` case had a second twist: checkpoints written by processes
that had already imported the older module lacked the flag entirely. The fix
was to stop trusting a stored flag and **derive the setting from the recorded
feature names** (`cross_series_from_state`), which are what the model was
actually trained on.

## 15. Leaderboard confirmation — first and second place (2026-08-23)

Two uploads: the cross-series ensemble on its own, and the same ensemble
blended with the GBM at the holdout-fitted weights (0.88 / 0.12).

| Metric | `44-v3-ens5` (with GBM) | `44-v3-ens4` (TFT only) | Better |
| --- | ---: | ---: | --- |
| MAE | **1.344468** | 1.354918 | ens5 |
| MSE | 6.343004 | **6.324466** | ens4 |
| RMSE | 2.518532 | **2.514849** | ens4 |
| MAPE | **14.099341** | 14.123867 | ens5 |
| sMAPE | **13.359564** | 13.484103 | ens5 |
| **WAPE** | **12.213854** | 12.308791 | **ens5** |

Both cleared the previous leader (12.409); the blend took first place by
**0.195**. MSE/RMSE favour the pure TFT, which is consistent with the blend
being tuned for WAPE — an L1 objective trades squared-error accuracy for
absolute-error accuracy.

### The GBM contribution was larger than the holdout predicted

| | Difference |
| --- | ---: |
| predicted from the internal holdout | 0.05 |
| realised on the leaderboard | **0.0949** |

Two independent measurements agreed on the *direction*, and the real effect
came in about twice the estimate. That is why the GBM ships despite the
holdout gain sitting inside the noise band.

### Cross-series features narrowed the calibration gap

| Submission | internal | leaderboard | offset |
| --- | ---: | ---: | ---: |
| v1 single TFT | 12.78 | 13.4112 | +0.63 |
| v2 4-seed baseline | 12.30 | 12.9006 | +0.60 |
| v3 4-seed cross-series | 11.90 | 12.3088 | **+0.41** |
| v3 + GBM blend | 11.85 | 12.2139 | **+0.36** |

The offset had been rock-steady at ~+0.6 across two submissions, then dropped
to ~+0.36 once the cross-series aggregates were added. The features improve
not just accuracy but **generalisation across time**: system-wide aggregates
encode the current regime, which transfers between fortnights, whereas
per-series patterns are more period-specific.

This matters for the private test, which sits a further 336 h out — the
feature family that shrank the gap to the validation window is exactly the one
that should hold up over a longer gap.

## 16. Final submission — `44-v4-ensemble` (2026-08-23)

Packaging the blend surfaced a scale mismatch: the booster had been fitted on
4320-step feature statistics while the bundle supplies the 3984-step ones the
neural members were trained with. Silent — no error, just a degraded blend.
Aligning them cut the archive-vs-reference gap from 0.358 to 0.060 (mean
0.0002, i.e. 0.002% of a typical prediction, which is the same order as a
boundary effect already measured to cost nothing).

| Submission | WAPE | Archive reproduces it? |
| --- | ---: | --- |
| `44-v3-ens5` | **12.213854** | no — needs 4320-step GBM statistics |
| `44-v4-ensemble` | 12.216778 | **yes, verified end-to-end** |

`v3-ens5` is 0.0029 better: 0.024% relative, about a fortieth of the measured
seed noise. Shipping it would mean embedding a second preprocessor in the
bundle to chase a difference far inside the noise band, on a window we are not
graded on. **`v4` ships** — the configuration whose archive was rehearsed in a
clean sandbox and whose score is measured rather than assumed.

### Final archive

38.6 MB: `predict.py`, `requirements.txt`, `checkpoint.pt` (4 cross-series TFT
members + preprocessor + encoder context), `gbm.pkl`, `src/dlam/` (7 modules).

| Check | Result |
| --- | --- |
| Runs the documented command, CPU-only, isolated directory | pass |
| 32,256 rows, correct schema, no NaNs, no negatives | pass |
| Context positioned for the test window (ends 2023-07-13, unlabelled) | pass |
| Reproduces the uploaded CSV | 97.7% of rows identical, mean gap 0.0002 |
| `scikit-learn` pinned exactly (the booster is a pickle) | pass |

Three further packaging bugs were caught by that rehearsal, none visible when
running from the repository:

1. `src/dlam/gbm.py` was not copied into the archive — `ModuleNotFoundError`.
2. The booster lived inside `checkpoint.pt`, so `torch.load` unpickled it
   eagerly and a missing scikit-learn would have taken the neural ensemble
   down with it. It now ships as a separate lazily-loaded `gbm.pkl`.
3. The statistics mismatch above.

---

## Exposé commitments

| Promised | Status |
| --- | --- |
| TFT | done |
| Systematic hyperparameter optimisation | done — section 5, no axis cleared the noise band |
| Naive / seasonal-naive baselines | done — section 1 |
| LSTM baseline | done — 0.1367 +- 0.0036 single, 0.1330 ensemble (section 11) |
| GBM baseline | done — 0.1539 -> 0.1414 (section 10) |
| Ensemble with LSTM / GBM / statistical | done — GBM ships at weight 0.12; LSTM measured and rejected (sections 11, 15) |
| Final submission packaged and verified | done — section 16 |
| **Additional dataset (BTS On-Time Performance)** | **outstanding** |
