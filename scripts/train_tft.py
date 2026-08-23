"""Train the TFT on the internal holdout split.

The public data ships no validation labels, so model selection uses an
internal holdout: the last 336 hours of `train.csv` are withheld, exactly
mirroring the real forecast task. Two holdout variants are scored each epoch:

* ``val``     -- target history runs right up to the forecast window
                 (the public validation setting).
* ``val_gap`` -- the last 336 encoder hours have their labels blanked out
                 (the private test setting, where validation labels are
                 never released).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dlam.data import build_panel  # noqa: E402
from dlam.dataset import WindowDataset  # noqa: E402
from dlam.metrics import METRIC_HEADER, format_metrics  # noqa: E402
from dlam.train import TrainConfig, train  # noqa: E402

HOLDOUT = 336


def parse_args() -> argparse.Namespace:
    """Parse hyperparameters from the command line."""
    p = argparse.ArgumentParser(description="Train the TFT forecaster.")
    p.add_argument("--encoder-len", type=int, default=504)
    p.add_argument("--decoder-len", type=int, default=336)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lstm-layers", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--stride", type=int, default=8)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--train-gaps", type=int, nargs="+", default=[0, 336])
    p.add_argument("--run-name", type=str, default="tft_base")
    p.add_argument("--arch", choices=["tft", "lstm"], default="tft")
    p.add_argument("--cross-series", action="store_true",
                   help="Add system-wide and zone-level covariate aggregates.")
    p.add_argument("--target-mode", choices=["zscore", "clim_residual"], default="zscore",
                   help="Normalise against the series mean, or against hour-of-week climatology.")
    p.add_argument("--save-epochs", action="store_true",
                   help="Keep a checkpoint per epoch for snapshot ensembling.")
    p.add_argument("--val-windows", type=int, default=3,
                   help="Number of consecutive 336h holdout windows (rolling origin).")
    p.add_argument("--limit-train-windows", type=int, default=0,
                   help="Smoke-test switch: cap the number of training windows.")
    return p.parse_args()


def main() -> None:
    """Build the internal split, train the TFT and report holdout metrics."""
    args = parse_args()
    cfg = TrainConfig(
        encoder_len=args.encoder_len,
        decoder_len=args.decoder_len,
        d_model=args.d_model,
        n_heads=args.n_heads,
        dropout=args.dropout,
        lstm_layers=args.lstm_layers,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        stride=args.stride,
        seed=args.seed,
        num_workers=args.num_workers,
        train_gaps=tuple(args.train_gaps),
        arch=args.arch,
        save_epochs=args.save_epochs,
    )

    train_df = pd.read_csv(ROOT / "data" / "train.csv", parse_dates=["timestamp"])
    n_steps = train_df["timestamp"].nunique()

    # Rolling-origin holdout: the last `val_windows` non-overlapping 336h
    # blocks. Overlapping windows share nearly all their targets, so a single
    # block is far too noisy to select hyperparameters on.
    val_starts = [n_steps - HOLDOUT * (i + 1) for i in range(args.val_windows)][::-1]
    fit_steps = min(val_starts)

    # Statistics and climatology see only the inner-training region.
    panel = build_panel(train_df, future=None, fit_steps=fit_steps,
                        target_mode=args.target_mode, cross_series=args.cross_series)
    print(f"panel: {panel.n_series} series x {panel.n_steps} steps, "
          f"{panel.known.shape[2]} known features")
    print(f"inner-train steps: {fit_steps}   holdout windows: {val_starts}")
    print(f"arch: {args.arch}   target mode: {args.target_mode}")

    last_train_start = fit_steps - cfg.decoder_len
    starts = np.arange(cfg.encoder_len, last_train_start + 1, cfg.stride, dtype=np.int64)
    train_ds = WindowDataset(
        panel, cfg.encoder_len, cfg.decoder_len, starts,
        gaps=cfg.train_gaps, rng_seed=cfg.seed,
    )
    if args.limit_train_windows:
        train_ds.index = train_ds.index[: args.limit_train_windows]
    print(f"training windows: {len(train_ds):,}")

    eval_loaders = {}
    for name, gaps in (("val", (0,)), ("val_gap", (HOLDOUT,))):
        ds = WindowDataset(
            panel, cfg.encoder_len, cfg.decoder_len, np.array(val_starts),
            gaps=gaps, rng_seed=0,
        )
        eval_loaders[name] = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False)
    print(f"holdout windows: {len(eval_loaders['val'].dataset)} "
          f"({args.val_windows} blocks x {panel.n_series} series)\n")

    out_dir = ROOT / "artifacts" / args.run_name
    model, history = train(panel, train_ds, eval_loaders, cfg, out_dir)

    print("\n" + METRIC_HEADER)
    print("-" * len(METRIC_HEADER))
    best = history["epochs"][history["best_epoch"] - 1]
    for name in eval_loaders:
        print(format_metrics(f"TFT ({name})", best[name]))
    print(f"\nbest epoch {history['best_epoch']}, artifacts in {out_dir}")


if __name__ == "__main__":
    main()
