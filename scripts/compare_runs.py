"""Tabulate every training run in `artifacts/` by holdout WAPE.

Reads each run's `history.json` so experiments stay comparable as the sweep
grows, and flags runs whose best epoch came early (a sign of overfitting).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FIELDS = ["d_model", "encoder_len", "dropout", "lr", "batch_size", "stride", "epochs"]


def parse_args() -> argparse.Namespace:
    """Parse the artifacts directory and sort key."""
    p = argparse.ArgumentParser(description="Compare training runs.")
    p.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    p.add_argument("--metric", default="WAPE")
    return p.parse_args()


def main() -> None:
    """Print one row per run, best first."""
    args = parse_args()
    rows = []
    for history_path in sorted(args.artifacts.glob("*/history.json")):
        try:
            history = json.loads(history_path.read_text())
        except json.JSONDecodeError:
            continue
        epochs = history.get("epochs") or []
        if not epochs:
            continue
        scored = [e for e in epochs if "val" in e]
        if not scored:
            continue
        best = min(scored, key=lambda e: e["val"][args.metric])
        cfg = history.get("config", {})
        rows.append(
            {
                "run": history_path.parent.name,
                "best": best["val"][args.metric],
                "gap": best.get("val_gap", {}).get(args.metric, float("nan")),
                "epoch": best["epoch"],
                "ran": len(epochs),
                "params": history.get("n_params", 0),
                "cfg": cfg,
            }
        )

    if not rows:
        print("No completed runs found.")
        return

    rows.sort(key=lambda r: r["best"])
    header = (f"{'run':<16s} {'WAPE':>8s} {'WAPE_gap':>9s} {'epoch':>7s} "
              f"{'params':>9s}  config")
    print(header)
    print("-" * (len(header) + 30))
    for r in rows:
        cfg = r["cfg"]
        summary = " ".join(f"{k[0] if k != 'batch_size' else 'bs'}={cfg[k]}"
                           for k in FIELDS if k in cfg)
        flag = "  <- early best (overfit?)" if r["epoch"] <= max(2, r["ran"] // 4) else ""
        print(f"{r['run']:<16s} {r['best']:>8.4f} {r['gap']:>9.4f} "
              f"{r['epoch']:>3d}/{r['ran']:<3d} {r['params']:>9,}  {summary}{flag}")

    print(f"\nbaseline to beat: seasonal_mean WAPE 0.3269 "
          f"(official leaderboard baseline 0.4810)")
    print(f"best run: {rows[0]['run']} at {rows[0]['best']:.4f} "
          f"({100 * (1 - rows[0]['best'] / 0.3269):.1f}% better than seasonal_mean)")


if __name__ == "__main__":
    main()
