"""Evaluate individual checkpoints and their ensemble on the shared holdout.

Both training runs so far plateau after 2-3 epochs and then drift, which is
the signature of a small *effective* sample size rather than of insufficient
capacity: consecutive windows overlap almost entirely, so the training region
holds only ~9 independent two-week windows. When single-model variance
dominates, averaging several models is usually worth more than growing one.

Averages the median (q=0.5) forecasts, which is appropriate for WAPE: the
metric is linear in the errors, so an average of unbiased forecasts cannot be
worse in expectation than the mean of their individual scores.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dlam.data import build_panel  # noqa: E402
from dlam.dataset import WindowDataset  # noqa: E402
from dlam.metrics import METRIC_HEADER, all_metrics, format_metrics  # noqa: E402
from dlam.models import model_from_blob  # noqa: E402
from dlam.tft import TFTConfig  # noqa: E402
from dlam.train import pick_device  # noqa: E402

HOLDOUT = 336


def parse_args() -> argparse.Namespace:
    """Parse the checkpoints to combine."""
    p = argparse.ArgumentParser(description="Score checkpoints and their ensemble.")
    p.add_argument("--runs", nargs="+", required=True,
                   help="Run names under artifacts/, or paths to .pt files.")
    p.add_argument("--val-windows", type=int, default=3)
    p.add_argument("--gap", type=int, default=0)
    return p.parse_args()


def resolve(run: str) -> Path:
    """Accept either a run name or an explicit checkpoint path."""
    path = Path(run)
    return path if path.suffix == ".pt" else ROOT / "artifacts" / run / "best.pt"


@torch.no_grad()
def predict(checkpoint: Path, panel, val_starts, gap: int, device) -> tuple[np.ndarray, np.ndarray]:
    """Return (predictions, actuals) for one checkpoint over the holdout."""
    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = model_from_blob(blob).to(device).eval()
    cfg = model.cfg

    ds = WindowDataset(panel, cfg.encoder_len, cfg.decoder_len,
                       np.array(val_starts), gaps=(gap,), rng_seed=0)
    loader = DataLoader(ds, batch_size=32, shuffle=False)

    preds, actuals = [], []
    median = cfg.quantiles.index(0.5)
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(batch["known"], batch["observed"], batch["static_real"], batch["series_idx"])
        sd = batch["target_sd"].view(-1, 1, 1)
        pred = out["prediction"] * sd + batch["target_offset"].unsqueeze(-1)
        preds.append(pred[..., median].float().cpu().numpy())
        actuals.append(batch["target"].float().cpu().numpy())
    return np.concatenate(preds), np.concatenate(actuals)


def main() -> None:
    """Score each checkpoint, then their mean forecast."""
    args = parse_args()
    device = pick_device()

    train_df = pd.read_csv(ROOT / "data" / "train.csv", parse_dates=["timestamp"])
    n_steps = train_df["timestamp"].nunique()
    val_starts = [n_steps - HOLDOUT * (i + 1) for i in range(args.val_windows)][::-1]
    fit_steps = min(val_starts)
    # Each checkpoint is scored under the panel matching its own target mode,
    # so runs using different parametrisations can still be ensembled -- mixing
    # them is itself a cheap source of error diversity.
    panels: dict[str, object] = {}

    def panel_for(mode: str):
        """Cache one panel per target mode."""
        if mode not in panels:
            panels[mode] = build_panel(train_df, future=None, fit_steps=fit_steps,
                                       target_mode=mode)
        return panels[mode]

    print(f"holdout blocks {val_starts}, stats on {fit_steps} steps, gap={args.gap}\n")

    print(METRIC_HEADER)
    print("-" * len(METRIC_HEADER))
    collected, actual = [], None
    for run in args.runs:
        checkpoint = resolve(run)
        if not checkpoint.exists():
            print(f"  (skipping {run}: no checkpoint)")
            continue
        head = torch.load(checkpoint, map_location="cpu", weights_only=False)
        mode = (head.get("preprocessor") or {}).get("target_mode", "zscore")
        pred, truth = predict(checkpoint, panel_for(mode), val_starts, args.gap, device)
        actual = truth if actual is None else actual
        collected.append(pred)
        print(format_metrics(f"{Path(run).name} [{mode[:4]}]", all_metrics(truth, pred)))

    if len(collected) < 2:
        print("\nNeed at least two checkpoints to ensemble.")
        return

    ensemble = np.mean(collected, axis=0)
    scores = all_metrics(actual, ensemble)
    print("-" * len(METRIC_HEADER))
    print(format_metrics(f"ENSEMBLE (n={len(collected)})", scores))

    individual = [all_metrics(actual, p)["WAPE"] for p in collected]
    best_single = min(individual)
    print(f"\nbest single {best_single:.4f} -> ensemble {scores['WAPE']:.4f} "
          f"({100 * (1 - scores['WAPE'] / best_single):+.2f}% vs best single, "
          f"{100 * (1 - scores['WAPE'] / np.mean(individual)):+.2f}% vs mean single)")

    corr = np.corrcoef([p.ravel() - actual.ravel() for p in collected])
    off = corr[np.triu_indices_from(corr, k=1)]
    print(f"mean pairwise error correlation: {off.mean():.3f} "
          "(lower means more diversity, so more ensemble gain)")


if __name__ == "__main__":
    main()
