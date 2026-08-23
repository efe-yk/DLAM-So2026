"""Gradient-boosted trees on the same features the neural models see.

Third architecture for the ensemble, and the exposé's promised GBM baseline.
Uses scikit-learn's histogram gradient boosting rather than LightGBM: it is
the same algorithm family but has no OpenMP system dependency, which matters
because the private-evaluation machine must be able to run whatever we ship.

Structurally very different from the TFT and the LSTM -- axis-aligned splits
on per-timestep features, no sequence model at all. Because every covariate is
known for the forecast window, each timestep can be predicted independently;
the horizon needs no recursion. That difference is the point: ensemble gain
comes from decorrelated errors, and seed-ensembling TFTs is capped at 5.87%
by their 0.886 error correlation.

Trained with the absolute-error loss, matching the WAPE objective.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dlam.data import build_panel  # noqa: E402
from dlam.gbm import WINDOW_COLS, design_matrix  # noqa: E402
from dlam.metrics import METRIC_HEADER, all_metrics, format_metrics  # noqa: E402

HOLDOUT = 336


def parse_args() -> argparse.Namespace:
    """Parse protocol and model settings."""
    p = argparse.ArgumentParser(description="Gradient boosting reference/ensemble member.")
    p.add_argument("--val-windows", type=int, default=1,
                   help="Must match the split used by the models it will be blended with.")
    p.add_argument("--max-iter", type=int, default=400)
    p.add_argument("--learning-rate", type=float, default=0.05)
    p.add_argument("--max-leaf-nodes", type=int, default=63)
    p.add_argument("--min-samples-leaf", type=int, default=40)
    p.add_argument("--l2", type=float, default=1.0)
    p.add_argument("--max-features", type=float, default=1.0,
                   help="Fraction of features considered per split. The closest "
                        "analogue to dropout available here: sklearn has no DART.")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--target-mode", choices=["raw", "clim_residual"], default="raw",
                   help="Trees approximate a smooth seasonal curve expensively; "
                        "predicting the deviation from climatology can free that budget.")
    p.add_argument("--lags", type=int, nargs="*", default=[],
                   help="Target lags in hours. Only lags >= 672 are usable at private "
                        "test time, where the last label sits 336h before the window.")
    p.add_argument("--cov-windows", type=int, nargs="*", default=[],
                   help="Centred rolling-mean widths (hours) over the strongest "
                        "covariates. Legitimate because covariates are known for the "
                        "whole forecast window, so a centred window uses no future "
                        "target information -- it is the local context the sequence "
                        "models get for free and the trees otherwise lack.")
    p.add_argument("--cross-series", action="store_true",
                   help="Add system-wide and zone-level covariate aggregates.")
    p.add_argument("--predict-validation", action="store_true",
                   help="Refit on all training data and predict the public validation "
                        "window, writing a leaderboard-format CSV.")
    p.add_argument("--run-name", default="gbm")
    return p.parse_args()


def build_matrix(
    panel, index: np.ndarray, lags: list[int], cov_windows: list[int] = ()
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Design matrix, targets and per-row climatology offsets.

    Feature construction lives in :mod:`dlam.gbm` so inference builds exactly
    the same columns.
    """
    if lags:
        raise NotImplementedError(
            "Target lags were measured to add nothing (0.1539 -> 0.1544) and are "
            "not carried through to inference; drop --lags."
        )
    x = design_matrix(panel.known, index, panel.known_names, cov_windows)
    targets, offsets = [], []
    for s in range(panel.n_series):
        targets.append(panel.target_raw[s, index])
        offsets.append(panel.target_offset[s, index])
    return x, np.concatenate(targets), np.concatenate(offsets)


def main() -> None:
    """Fit the GBM, score it on the holdout, and cache its predictions."""
    args = parse_args()

    train_df = pd.read_csv(ROOT / "data" / "train.csv", parse_dates=["timestamp"])
    n_steps = train_df["timestamp"].nunique()
    val_starts = [n_steps - HOLDOUT * (i + 1) for i in range(args.val_windows)][::-1]
    fit_steps = min(val_starts)
    mode = "clim_residual" if args.target_mode == "clim_residual" else "zscore"
    panel = build_panel(train_df, future=None, fit_steps=fit_steps, target_mode=mode,
                        cross_series=args.cross_series)
    print(f"holdout blocks {val_starts}, fit on {fit_steps} steps, "
          f"{panel.known.shape[2]} features + series id + {len(args.lags)} lags")
    print(f"target mode: {args.target_mode}   lags: {args.lags or 'none'}   "
          f"cov windows: {args.cov_windows or 'none'}")

    train_idx = np.arange(fit_steps)
    eval_idx = np.concatenate([np.arange(s, s + HOLDOUT) for s in val_starts])

    x_train, y_train, off_train = build_matrix(panel, train_idx, args.lags, args.cov_windows)
    x_eval, y_eval, off_eval = build_matrix(panel, eval_idx, args.lags, args.cov_windows)

    # Fitting the deviation from climatology instead of the level itself.
    fit_target = y_train - off_train if args.target_mode == "clim_residual" else y_train
    ok = ~np.isnan(fit_target)
    print(f"train rows {ok.sum():,}   eval rows {len(y_eval):,}")

    model = HistGradientBoostingRegressor(
        loss="absolute_error",  # matches the WAPE objective
        max_iter=args.max_iter,
        learning_rate=args.learning_rate,
        max_leaf_nodes=args.max_leaf_nodes,
        min_samples_leaf=args.min_samples_leaf,
        l2_regularization=args.l2,
        max_features=args.max_features,
        categorical_features=[panel.known.shape[2]],  # the series id column
        early_stopping=False,
        random_state=args.seed,
    )
    started = time.time()
    model.fit(x_train[ok], fit_target[ok])
    print(f"fitted in {time.time() - started:.0f}s ({args.max_iter} iterations)")

    raw_pred = model.predict(x_eval)
    if args.target_mode == "clim_residual":
        raw_pred = raw_pred + off_eval
    pred = np.clip(raw_pred, 0.0, None)
    scores = all_metrics(y_eval, pred)
    print("\n" + METRIC_HEADER)
    print("-" * len(METRIC_HEADER))
    print(format_metrics("GBM", scores))

    # Cache holdout predictions so the blending step can combine architectures
    # without re-running any model. Shaped [n_series, n_eval_steps].
    out_dir = ROOT / "artifacts" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "holdout_pred.npy", pred.reshape(panel.n_series, -1))
    np.save(out_dir / "holdout_true.npy", y_eval.reshape(panel.n_series, -1))
    print(f"\ncached predictions in {out_dir}")

    print(f"\nfor reference: ridge 0.1665, TFT single ~0.128, "
          f"TFT 4-seed ensemble ~0.124")

    if args.predict_validation:
        # Refit on every labelled step, then predict the unlabelled window.
        # Feature statistics and climatology come from the same panel, so the
        # covariate aggregates are computed over the validation rows too.
        from dlam.data import load_frames
        train_df, val_input, val_index = load_frames(ROOT / "data")
        # Normalisation must use the same window the neural models were fitted
        # with: the submission bundle carries one preprocessor, and feeding the
        # booster differently-scaled features silently degrades the blend.
        full = build_panel(train_df, val_input, fit_steps=fit_steps,
                           target_mode=mode, cross_series=args.cross_series)
        fit_idx = np.arange(n_steps)
        pred_idx = np.arange(n_steps, full.n_steps)

        xf, yf, off_f = build_matrix(full, fit_idx, args.lags, args.cov_windows)
        xp, _, off_p = build_matrix(full, pred_idx, args.lags, args.cov_windows)
        target = yf - off_f if args.target_mode == "clim_residual" else yf
        good = ~np.isnan(target)

        final = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=args.max_iter,
            learning_rate=args.learning_rate, max_leaf_nodes=args.max_leaf_nodes,
            min_samples_leaf=args.min_samples_leaf, l2_regularization=args.l2,
            max_features=args.max_features,
            categorical_features=[full.known.shape[2]],
            early_stopping=False, random_state=args.seed,
        )
        final.fit(xf[good], target[good])
        out = final.predict(xp)
        if args.target_mode == "clim_residual":
            out = out + off_p
        out = np.clip(out, 0.0, None).reshape(full.n_series, -1)

        frame = pd.DataFrame({
            "series_id": np.repeat(full.series_ids, out.shape[1]),
            "timestamp": np.tile(full.times[n_steps:], full.n_series),
            "prediction": out.ravel(),
        })
        merged = val_index[["series_id", "timestamp"]].merge(
            frame, on=["series_id", "timestamp"], how="left")
        if merged["prediction"].isna().any():
            raise ValueError("Some forecast-index rows received no prediction.")
        path = out_dir / "validation_predictions.csv"
        merged.to_csv(path, index=False)
        print(f"\nrefit on {n_steps} steps (stats from {fit_steps}); "
              f"wrote {len(merged)} validation rows to {path}")

        # Persist the full-data booster together with the settings inference has
        # to mirror, so the submission can rebuild identical features.
        import pickle
        with open(out_dir / "gbm.pkl", "wb") as fh:
            pickle.dump({
                "model": final,
                "cov_windows": list(args.cov_windows),
                "target_mode": args.target_mode,
                "cross_series": bool(args.cross_series),
                "window_cols": list(WINDOW_COLS),
                "n_known": int(full.known.shape[2]),
                "fit_steps": int(fit_steps),
                "trained_on_steps": int(n_steps),
            }, fh)
        size = (out_dir / "gbm.pkl").stat().st_size / 1e6
        print(f"saved booster to {out_dir / 'gbm.pkl'} ({size:.1f} MB)")

        # Persist the full-data booster plus the settings inference must mirror.
        import pickle
        blob = {
            "model": final,
            "cov_windows": list(args.cov_windows),
            "lags": list(args.lags),
            "target_mode": args.target_mode,
            "cross_series": bool(args.cross_series),
            "strong_cols": list(CROSS_SERIES_COLS),
            "fit_steps": int(n_steps),
        }
        with open(out_dir / "gbm.pkl", "wb") as fh:
            pickle.dump(blob, fh)
        print(f"saved booster to {out_dir / 'gbm.pkl'} "
              f"({(out_dir / 'gbm.pkl').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
