"""Score the course baselines on the rolling-origin holdout.

The public dataset ships no validation labels, so evaluation uses the last
`--val-windows` non-overlapping 336-hour blocks of `train.csv`. Each block is
forecast using only the history that precedes it, mirroring the real task.
A single block is too noisy for model selection: consecutive windows overlap
almost entirely, so six months of hourly data contains only ~12 genuinely
independent two-week windows.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "student" / "baseline"))

from baselines import make_all_baselines  # noqa: E402
from dlam.metrics import METRIC_HEADER, all_metrics, format_metrics  # noqa: E402

HOLDOUT = 336


def seasonal_hour_of_week(train: pd.DataFrame, index: pd.DataFrame, weeks: int = 8) -> pd.DataFrame:
    """Per-series hour-of-week mean over the most recent `weeks` of history."""
    recent = train[train["timestamp"] >= train["timestamp"].max() - pd.Timedelta(weeks=weeks)].copy()
    recent["_how"] = recent["timestamp"].dt.dayofweek * 24 + recent["timestamp"].dt.hour
    profile = recent.groupby(["series_id", "_how"])["target"].mean().rename("prediction").reset_index()
    keyed = index.copy()
    keyed["_how"] = keyed["timestamp"].dt.dayofweek * 24 + keyed["timestamp"].dt.hour
    out = keyed.merge(profile, on=["series_id", "_how"], how="left")
    out["prediction"] = out["prediction"].fillna(train["target"].mean())
    return out[["series_id", "timestamp", "prediction"]]


def main() -> None:
    """Score every baseline across the rolling holdout blocks."""
    parser = argparse.ArgumentParser(description="Score baselines on the rolling holdout.")
    parser.add_argument("--val-windows", type=int, default=3)
    args = parser.parse_args()

    train = pd.read_csv(ROOT / "data" / "train.csv", parse_dates=["timestamp"])
    train = train.sort_values(["series_id", "timestamp"]).reset_index(drop=True)
    times = np.sort(train["timestamp"].unique())

    collected: dict[str, list[np.ndarray]] = {}
    truths: list[np.ndarray] = []

    for block in range(args.val_windows)[::-1]:
        end = len(times) - HOLDOUT * block
        start = end - HOLDOUT
        window_times = times[start:end]
        history = train[train["timestamp"] < window_times[0]]
        window = train[train["timestamp"].isin(window_times)]
        index = window[["series_id", "timestamp"]].copy()
        truth = window[["series_id", "timestamp", "target"]].sort_values(["series_id", "timestamp"])
        print(f"block {args.val_windows - block}: {window_times[0]} -> {window_times[-1]} "
              f"(history {len(history) // train['series_id'].nunique()} steps)")

        predictions = make_all_baselines(history, index)
        predictions["how_mean_8w"] = seasonal_hour_of_week(history, index)

        truths.append(truth["target"].to_numpy())
        for name, frame in predictions.items():
            merged = truth.merge(frame, on=["series_id", "timestamp"], how="left")
            assert merged["prediction"].notna().all(), name
            collected.setdefault(name, []).append(merged["prediction"].to_numpy())

    actual = np.concatenate(truths)
    print(f"\nevaluated on {len(actual):,} points "
          f"({args.val_windows} blocks x 96 series x {HOLDOUT}h)\n")
    print(METRIC_HEADER)
    print("-" * len(METRIC_HEADER))
    results = {}
    for name, parts in collected.items():
        scores = all_metrics(actual, np.concatenate(parts))
        results[name] = scores
        print(format_metrics(name, scores))

    best = min(results.items(), key=lambda kv: kv[1]["WAPE"])
    print(f"\nBest baseline on WAPE: {best[0]} = {best[1]['WAPE']:.4f}")


if __name__ == "__main__":
    main()
