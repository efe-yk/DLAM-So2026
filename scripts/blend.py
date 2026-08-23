"""Combine architectures into the final forecast.

Blends hierarchically: seeds of one architecture are averaged first, then the
per-architecture voices are combined. A flat average over all members would
let whichever architecture has the most seeds dominate — four TFT seeds would
carry 4/6 of the weight while being 0.886-correlated with each other, which is
close to giving one model four votes.

Members must earn inclusion. Seed-ensembling TFTs alone is bounded by
`sqrt(rho) = 5.87%`, so extra gain has to come from architectures whose errors
decorrelate; this script measures that correlation directly and reports what
each addition is actually worth.
"""

from __future__ import annotations

import argparse
import itertools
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
from dlam.train import pick_device  # noqa: E402

HOLDOUT = 336


def parse_args() -> argparse.Namespace:
    """Parse the members of each architecture group."""
    p = argparse.ArgumentParser(description="Blend architectures.")
    p.add_argument("--tft", nargs="*", default=[], help="TFT run names.")
    p.add_argument("--lstm", nargs="*", default=[], help="LSTM run names.")
    p.add_argument("--cached", nargs="*", default=[],
                   help="Runs with a cached holdout_pred.npy (e.g. gbm).")
    p.add_argument("--val-windows", type=int, default=1)
    p.add_argument("--grid", type=float, default=0.1,
                   help="Weight-search step. Coarse on purpose: fitting weights "
                        "on a small holdout is itself a way to overfit.")
    return p.parse_args()


@torch.no_grad()
def torch_predictions(run: str, panel, val_starts, device) -> tuple[np.ndarray, np.ndarray]:
    """Holdout predictions and actuals for one checkpoint, shaped [S, H]."""
    blob = torch.load(ROOT / "artifacts" / run / "best.pt", map_location="cpu",
                      weights_only=False)
    model = model_from_blob(blob).to(device).eval()
    cfg = model.cfg
    ds = WindowDataset(panel, cfg.encoder_len, cfg.decoder_len,
                       np.array(val_starts), gaps=(0,), rng_seed=0)
    preds, actuals = [], []
    median = cfg.quantiles.index(0.5)
    for batch in DataLoader(ds, batch_size=32, shuffle=False):
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(batch["known"], batch["observed"], batch["static_real"],
                    batch["series_idx"])
        pred = out["prediction"] * batch["target_sd"].view(-1, 1, 1) \
            + batch["target_offset"].unsqueeze(-1)
        preds.append(pred[..., median].float().cpu().numpy())
        actuals.append(batch["target"].float().cpu().numpy())
    return np.concatenate(preds), np.concatenate(actuals)


def main() -> None:
    """Score each architecture, measure cross-architecture correlation, blend."""
    args = parse_args()
    device = pick_device()

    train_df = pd.read_csv(ROOT / "data" / "train.csv", parse_dates=["timestamp"])
    n_steps = train_df["timestamp"].nunique()
    val_starts = [n_steps - HOLDOUT * (i + 1) for i in range(args.val_windows)][::-1]
    fit_steps = min(val_starts)

    panels: dict[str, object] = {}
    actual = None
    groups: dict[str, list[np.ndarray]] = {}

    for label, runs in (("TFT", args.tft), ("LSTM", args.lstm)):
        for run in runs:
            path = ROOT / "artifacts" / run / "best.pt"
            if not path.exists():
                print(f"  (skip {run}: no checkpoint)")
                continue
            blob = torch.load(path, map_location="cpu", weights_only=False)
            prep = blob.get("preprocessor") or {}
            key = (prep.get("target_mode", "zscore"), cross_series_from_state(prep))
            if key not in panels:
                panels[key] = build_panel(train_df, future=None, fit_steps=fit_steps,
                                          target_mode=key[0], cross_series=key[1])
            pred, truth = torch_predictions(run, panels[key], val_starts, device)
            actual = truth if actual is None else actual
            groups.setdefault(label, []).append(pred)
            print(format_metrics(f"  {run}", all_metrics(truth, pred)))

    for run in args.cached:
        cache = ROOT / "artifacts" / run
        pred = np.load(cache / "holdout_pred.npy")
        truth = np.load(cache / "holdout_true.npy")
        actual = truth if actual is None else actual
        groups.setdefault(run.upper(), []).append(pred)
        print(format_metrics(f"  {run}", all_metrics(truth, pred)))

    if not groups:
        raise SystemExit("No members found.")

    # --- one voice per architecture --------------------------------------
    voices = {name: np.mean(members, axis=0) for name, members in groups.items()}
    print("\n" + METRIC_HEADER)
    print("-" * len(METRIC_HEADER))
    for name, voice in voices.items():
        n = len(groups[name])
        print(format_metrics(f"{name} (mean of {n})", all_metrics(actual, voice)))

    # --- cross-architecture error correlation -----------------------------
    names = list(voices)
    if len(names) > 1:
        print("\n=== cross-architecture error correlation ===")
        errs = {n: (voices[n] - actual).ravel() for n in names}
        for a, b in itertools.combinations(names, 2):
            rho = float(np.corrcoef(errs[a], errs[b])[0, 1])
            bound = 100 * (1 - np.sqrt(rho)) if rho > 0 else 100.0
            print(f"  {a:12s} vs {b:12s}  rho={rho:.3f}   "
                  f"(ceiling for an infinite blend: {bound:.1f}%)")

    # --- blending ----------------------------------------------------------
    best_single = min(wape(actual, v) for v in voices.values())
    flat = np.mean(list(voices.values()), axis=0)
    print("\n" + METRIC_HEADER)
    print("-" * len(METRIC_HEADER))
    print(format_metrics("BLEND (equal)", all_metrics(actual, flat)))

    if len(names) > 1:
        step = args.grid
        grid = np.arange(0.0, 1.0 + 1e-9, step)
        best_w, best_score = None, float("inf")
        for combo in itertools.product(grid, repeat=len(names)):
            total = sum(combo)
            if total <= 0:
                continue
            weights = np.array(combo) / total
            blended = sum(w * voices[n] for w, n in zip(weights, names))
            score = wape(actual, blended)
            if score < best_score:
                best_score, best_w = score, weights
        blended = sum(w * voices[n] for w, n in zip(best_w, names))
        print(format_metrics("BLEND (weighted)", all_metrics(actual, blended)))
        print("\n  weights: " + ", ".join(f"{n}={w:.2f}" for n, w in zip(names, best_w)))
        gain = 100 * (1 - best_score / wape(actual, flat))
        print(f"  weighted vs equal: {gain:+.2f}%  "
              f"({'keep equal — inside noise' if abs(gain) < 1.5 else 'weighting helps'})")

    print(f"\n  best single voice {best_single:.4f} -> "
          f"equal blend {wape(actual, flat):.4f} "
          f"({100 * (1 - wape(actual, flat) / best_single):+.2f}%)")


if __name__ == "__main__":
    main()
