"""Diagnose a trained checkpoint on the internal holdout.

Breaks the error down by horizon step, series and hour-of-day, and reads out
the TFT's variable-selection weights so we can see which covariates the model
actually relies on.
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

from dlam.data import build_panel, cross_series_from_state  # noqa: E402
from dlam.dataset import WindowDataset  # noqa: E402
from dlam.metrics import METRIC_HEADER, all_metrics, format_metrics, wape  # noqa: E402
from dlam.models import model_from_blob  # noqa: E402
from dlam.tft import TFTConfig  # noqa: E402
from dlam.train import pick_device  # noqa: E402

HOLDOUT = 336


def parse_args() -> argparse.Namespace:
    """Parse the checkpoint location."""
    p = argparse.ArgumentParser(description="Analyse a trained TFT checkpoint.")
    p.add_argument("--run-name", default="tft_v1")
    p.add_argument("--gap", type=int, default=0, help="Label blackout used at eval time.")
    p.add_argument("--val-windows", type=int, default=3,
                   help="Must match the protocol the run was trained under.")
    return p.parse_args()


def main() -> None:
    """Score the holdout and print error and attribution breakdowns."""
    args = parse_args()
    device = pick_device()
    ckpt_path = ROOT / "artifacts" / args.run_name / "best.pt"
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    model = model_from_blob(blob).to(device).eval()
    cfg = model.cfg
    print(f"loaded {ckpt_path} (epoch {blob['epoch']}, val WAPE {blob['val_wape']:.4f})")

    train_df = pd.read_csv(ROOT / "data" / "train.csv", parse_dates=["timestamp"])
    n_steps = train_df["timestamp"].nunique()
    # Mirror the training protocol exactly, or the numbers are not comparable.
    val_starts = [n_steps - HOLDOUT * (i + 1) for i in range(args.val_windows)][::-1]
    fit_steps = blob.get("fit_steps") or min(val_starts)
    prep_state = blob.get("preprocessor") or {}
    target_mode = prep_state.get("target_mode", "zscore")
    cross_series = cross_series_from_state(prep_state)
    panel = build_panel(train_df, future=None, fit_steps=fit_steps,
                        target_mode=target_mode, cross_series=cross_series)
    print(f"holdout blocks {val_starts}, feature stats on {fit_steps} steps, "
          f"target mode {target_mode}")

    ds = WindowDataset(
        panel, cfg.encoder_len, cfg.decoder_len, np.array(val_starts),
        gaps=(args.gap,), rng_seed=0,
    )
    loader = DataLoader(ds, batch_size=16, shuffle=False)

    preds, actuals, series_idx, dec_starts = [], [], [], []
    attn, enc_w, dec_w, stat_w = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(batch["known"], batch["observed"], batch["static_real"],
                        batch["series_idx"], need_weights=True)
            sd = batch["target_sd"].view(-1, 1, 1)
            pred = out["prediction"] * sd + batch["target_offset"].unsqueeze(-1)
            preds.append(pred[..., cfg.quantiles.index(0.5)].cpu().numpy())
            actuals.append(batch["target"].cpu().numpy())
            series_idx.append(batch["series_idx"].cpu().numpy())
            dec_starts.append(batch["dec_start"].cpu().numpy())
            attn.append(out["attention"].cpu().numpy())
            enc_w.append(out["encoder_weights"].cpu().numpy())
            dec_w.append(out["decoder_weights"].cpu().numpy())
            stat_w.append(out["static_weights"].cpu().numpy())

    pred = np.concatenate(preds)          # [N, H]
    actual = np.concatenate(actuals)      # [N, H]
    sidx = np.concatenate(series_idx)
    starts = np.concatenate(dec_starts)

    print("\n" + METRIC_HEADER)
    print("-" * len(METRIC_HEADER))
    print(format_metrics(f"TFT (gap={args.gap})", all_metrics(actual, pred)))

    # --- per holdout block -----------------------------------------------
    # Block-to-block spread bounds how much of a run-to-run difference is
    # signal rather than noise.
    print("\n=== WAPE by holdout block ===")
    block_scores = []
    for start in sorted(np.unique(starts)):
        sel = starts == start
        w = wape(actual[sel], pred[sel])
        block_scores.append(w)
        label = str(pd.Timestamp(panel.times[start]).date())
        print(f"  block starting {label}: WAPE {w:.4f}  (n={sel.sum()} series)")
    print(f"  spread across blocks: {min(block_scores):.4f} - {max(block_scores):.4f} "
          f"(std {np.std(block_scores):.4f})")

    # --- error by horizon step ------------------------------------------
    print("\n=== WAPE by horizon block (24h blocks) ===")
    for block in range(0, cfg.decoder_len, 24):
        sl = slice(block, block + 24)
        w = wape(actual[:, sl], pred[:, sl])
        day = block // 24 + 1
        print(f"  day {day:2d} (h{block:3d}-{block+23:3d}): WAPE {w:.4f}  {'#' * int(w * 200)}")

    # --- error by series -------------------------------------------------
    unique_series = np.unique(sidx)
    per_series = np.array([wape(actual[sidx == s], pred[sidx == s]) for s in unique_series])
    order = np.argsort(per_series)
    names = [panel.series_ids[unique_series[i]] for i in range(len(unique_series))]
    print("\n=== per-series WAPE (pooled over blocks) ===")
    print(f"  best  : {', '.join(f'{names[i]}={per_series[i]:.3f}' for i in order[:5])}")
    print(f"  worst : {', '.join(f'{names[i]}={per_series[i]:.3f}' for i in order[-5:])}")
    print(f"  spread: min {per_series.min():.3f}  median {np.median(per_series):.3f}  "
          f"max {per_series.max():.3f}")

    # --- error by hour of day -------------------------------------------
    # Each row has its own decoder window, so hours are resolved per row.
    offsets = np.arange(cfg.decoder_len)
    all_hours = pd.DatetimeIndex(panel.times).hour.to_numpy()
    hours = all_hours[starts[:, None] + offsets[None, :]]  # [N, H]
    print("\n=== WAPE by hour of day ===")
    for h in range(24):
        sel = hours == h
        w = wape(actual[sel], pred[sel])
        print(f"  {h:02d}:00  WAPE {w:.4f}  (mean target {actual[sel].mean():5.2f})  "
              f"{'#' * int(w * 200)}")

    # --- bias -------------------------------------------------------------
    resid = pred - actual
    print(f"\n=== bias === mean residual {resid.mean():+.4f}  "
          f"(as % of mean target: {100 * resid.mean() / actual.mean():+.2f}%)")

    # --- variable selection ----------------------------------------------
    enc_weights = np.concatenate(enc_w).mean(axis=(0, 1))
    dec_weights = np.concatenate(dec_w).mean(axis=(0, 1))
    names = panel.known_names
    print("\n=== decoder variable selection (top 12) ===")
    for i in np.argsort(dec_weights)[::-1][:12]:
        print(f"  {names[i]:42s} {dec_weights[i]:.4f}  {'#' * int(dec_weights[i] * 300)}")

    enc_names = names + ["target_history", "target_available"]
    print("\n=== encoder variable selection (top 12) ===")
    for i in np.argsort(enc_weights)[::-1][:12]:
        print(f"  {enc_names[i]:42s} {enc_weights[i]:.4f}  {'#' * int(enc_weights[i] * 300)}")

    attention = np.concatenate(attn).mean(axis=(0, 1))
    enc_share = attention[: cfg.encoder_len].sum()
    print(f"\n=== attention === mass on encoder {enc_share:.3f}, on decoder {1 - enc_share:.3f}")


if __name__ == "__main__":
    main()
