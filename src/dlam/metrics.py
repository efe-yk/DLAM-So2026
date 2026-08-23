"""Leaderboard metrics for the DLAM time series project.

The public leaderboard reports MAE, MSE, RMSE, MAPE, sMAPE and WAPE.
Lower is better for all of them; WAPE is the primary metric.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-8


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error."""
    return float(np.mean(np.abs(y_true - y_pred)))


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean squared error."""
    return float(np.mean((y_true - y_pred) ** 2))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error."""
    return float(np.sqrt(mse(y_true, y_pred)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute percentage error, in percent."""
    return float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), EPS))) * 100.0)


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Symmetric mean absolute percentage error, in percent."""
    denom = np.maximum((np.abs(y_true) + np.abs(y_pred)) / 2.0, EPS)
    return float(np.mean(np.abs(y_true - y_pred) / denom) * 100.0)


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted absolute percentage error: sum|err| / sum|actual|.

    This is the primary leaderboard metric. Because the denominator is a
    global sum, minimising WAPE is equivalent to minimising total absolute
    error on the raw target scale -- which is why training uses an L1-type
    loss in original units rather than per-series normalised units.
    """
    return float(np.sum(np.abs(y_true - y_pred)) / max(np.sum(np.abs(y_true)), EPS))


def all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute every leaderboard metric for a prediction vector."""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: {y_true.shape} vs {y_pred.shape}")
    return {
        "WAPE": wape(y_true, y_pred),
        "MAE": mae(y_true, y_pred),
        "MSE": mse(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAPE": mape(y_true, y_pred),
        "sMAPE": smape(y_true, y_pred),
    }


def format_metrics(name: str, scores: dict[str, float]) -> str:
    """Render one metric row for console tables."""
    return (
        f"{name:<22s} {scores['WAPE']:>8.4f} {scores['MAE']:>8.3f} {scores['MSE']:>9.3f} "
        f"{scores['RMSE']:>8.3f} {scores['MAPE']:>8.2f} {scores['sMAPE']:>8.2f}"
    )


METRIC_HEADER = (
    f"{'model':<22s} {'WAPE':>8s} {'MAE':>8s} {'MSE':>9s} {'RMSE':>8s} {'MAPE%':>8s} {'sMAPE%':>8s}"
)
