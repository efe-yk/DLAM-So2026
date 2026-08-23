"""Generate leaderboard predictions for the public validation window.

Runs the exact code path the final submission uses -- context block plus
:func:`dlam.infer.forecast` -- so a bug here surfaces before private
evaluation rather than during it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dlam.data import (KNOWN_COLS, Preprocessor, _pivot, build_panel,  # noqa: E402
                       cross_series_from_state, load_frames)
from dlam.infer import forecast  # noqa: E402
from dlam.models import model_from_blob  # noqa: E402
from dlam.tft import TFTConfig  # noqa: E402
from dlam.train import pick_device  # noqa: E402

HOLDOUT = 336


def parse_args() -> argparse.Namespace:
    """Parse checkpoint and output locations."""
    p = argparse.ArgumentParser(description="Write validation predictions.")
    p.add_argument("--run-name", default=None, help="Single run.")
    p.add_argument("--runs", nargs="+", default=None,
                   help="Several runs; their median forecasts are averaged. "
                        "Each model is featurised under its own target mode.")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--fit-steps", type=int, default=None,
                   help="Override the number of steps used for feature statistics.")
    return p.parse_args()


def main() -> None:
    """Load a checkpoint and write `series_id,timestamp,prediction`."""
    args = parse_args()
    device = pick_device()
    runs = args.runs or ([args.run_name] if args.run_name else None)
    if not runs:
        raise SystemExit("Pass --run-name or --runs.")

    train_df, val_input, val_index = load_frames(ROOT / "data")
    n_train_steps = train_df["timestamp"].nunique()
    panels: dict[tuple[int, str], object] = {}
    members = []

    for run in runs:
        run_dir = ROOT / "artifacts" / run
        blob = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
        model = model_from_blob(blob).to(device).eval()
        cfg = model.cfg
        print(f"{run}: epoch {blob['epoch']}, holdout WAPE {blob['val_wape']:.4f}")

        # Reproduce the statistics each model was trained with. The encoder's
        # target history is normalised against that model's target mode;
        # rebuilding under a different one would silently rescale it.
        fit_steps = args.fit_steps or blob.get("fit_steps") or (n_train_steps - HOLDOUT)
        prep_state = blob.get("preprocessor") or {}
        target_mode = prep_state.get("target_mode", "zscore")
        cross_series = cross_series_from_state(prep_state)
        key = (fit_steps, target_mode, cross_series)
        if key not in panels:
            panels[key] = build_panel(train_df, val_input, fit_steps=fit_steps,
                                      target_mode=target_mode, cross_series=cross_series)
        panel = panels[key]

        preprocessor = (Preprocessor.from_state_dict(blob["preprocessor"])
                        if blob.get("preprocessor") else panel.preprocessor)
        # Checkpoints written before `zone_labels` existed cannot recompute the
        # zone aggregates. The panel's preprocessor carries identical statistics
        # (same split, same mode), so fall back to it.
        if preprocessor.cross_series and preprocessor.zone_labels is None:
            preprocessor = panel.preprocessor

        enc = cfg.encoder_len
        start = n_train_steps  # first validation index
        # Raw covariates for the encoder window, so the featuriser can
        # interpolate across the boundary as it did during training.
        context_times = panel.times[start - enc:start]
        context_raw = _pivot(
            train_df[train_df["timestamp"].isin(context_times)],
            np.array(panel.series_ids), context_times, KNOWN_COLS,
        )
        members.append(forecast(
            model, preprocessor, val_input, val_index,
            panel.known[:, start - enc : start],
            panel.target_norm[:, start - enc : start],
            panel.target_known[:, start - enc : start].astype(np.float32),
            device,
            context_raw=context_raw,
        ))

    predictions = members[0][["series_id", "timestamp"]].copy()
    predictions["prediction"] = np.mean([m["prediction"].to_numpy() for m in members], axis=0)
    if len(members) > 1:
        spread = np.std([m["prediction"].to_numpy() for m in members], axis=0).mean()
        print(f"\naveraged {len(members)} models; mean member disagreement {spread:.3f}")

    default_name = runs[0] if len(runs) == 1 else "ensemble"
    output = args.output or ROOT / "artifacts" / f"{default_name}_validation_predictions.csv"
    predictions.to_csv(output, index=False)

    expected = len(val_index)
    print(f"wrote {output}  rows={len(predictions)} (expected {expected})")
    assert len(predictions) == expected, "row count does not match the forecast index"
    assert list(predictions.columns) == ["series_id", "timestamp", "prediction"]
    print(predictions["prediction"].describe().round(3).to_dict())


if __name__ == "__main__":
    main()
