"""Per-series ridge regression on the same features the TFT sees.

Establishes how much of the achievable accuracy is simply linear in the
known-future covariates. If the TFT barely beats this, the remaining error is
mostly irreducible noise and further model scaling is wasted effort; a wide
margin means the deep model is genuinely capturing non-linear structure.

Uses the identical rolling-origin protocol as training, so the numbers are
directly comparable to holdout WAPE.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dlam.data import build_panel  # noqa: E402
from dlam.metrics import METRIC_HEADER, all_metrics, format_metrics  # noqa: E402

HOLDOUT = 336


def ridge_fit(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Closed-form ridge solution with an unpenalised intercept."""
    x = np.concatenate([x, np.ones((len(x), 1), dtype=np.float64)], axis=1)
    penalty = alpha * np.eye(x.shape[1])
    penalty[-1, -1] = 0.0
    return np.linalg.solve(x.T @ x + penalty, x.T @ y)


def main() -> None:
    """Fit per-series ridge models and score them on the holdout blocks."""
    p = argparse.ArgumentParser(description="Linear reference on TFT features.")
    p.add_argument("--val-windows", type=int, default=3)
    p.add_argument("--alphas", type=float, nargs="+", default=[1.0, 10.0, 100.0, 1000.0])
    args = p.parse_args()

    train_df = pd.read_csv(ROOT / "data" / "train.csv", parse_dates=["timestamp"])
    n_steps = train_df["timestamp"].nunique()
    val_starts = [n_steps - HOLDOUT * (i + 1) for i in range(args.val_windows)][::-1]
    fit_steps = min(val_starts)
    panel = build_panel(train_df, future=None, fit_steps=fit_steps)
    print(f"holdout blocks {val_starts}, fit on {fit_steps} steps, "
          f"{panel.known.shape[2]} features\n")

    eval_idx = np.concatenate([np.arange(s, s + HOLDOUT) for s in val_starts])

    print(METRIC_HEADER)
    print("-" * len(METRIC_HEADER))
    best = None
    for alpha in args.alphas:
        preds, actuals = [], []
        for s in range(panel.n_series):
            x_fit = panel.known[s, :fit_steps].astype(np.float64)
            y_fit = panel.target_raw[s, :fit_steps].astype(np.float64)
            ok = ~np.isnan(y_fit)
            weights = ridge_fit(x_fit[ok], y_fit[ok], alpha)

            x_eval = panel.known[s, eval_idx].astype(np.float64)
            x_eval = np.concatenate([x_eval, np.ones((len(x_eval), 1))], axis=1)
            preds.append(x_eval @ weights)
            actuals.append(panel.target_raw[s, eval_idx].astype(np.float64))

        scores = all_metrics(np.concatenate(actuals), np.concatenate(preds))
        print(format_metrics(f"ridge(alpha={alpha:g})", scores))
        if best is None or scores["WAPE"] < best[1]["WAPE"]:
            best = (alpha, scores)

    tft = 0.1341
    seasonal = 0.3269
    print(f"\nbest ridge      : {best[1]['WAPE']:.4f}  (alpha={best[0]:g})")
    print(f"seasonal_mean   : {seasonal:.4f}")
    print(f"TFT             : {tft:.4f}")
    print(f"\nTFT improvement over the linear model on identical features: "
          f"{100 * (1 - tft / best[1]['WAPE']):.1f}%")


if __name__ == "__main__":
    main()
