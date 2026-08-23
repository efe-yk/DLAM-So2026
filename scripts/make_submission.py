"""Assemble `final_submission.zip` from a trained checkpoint.

Builds a self-contained bundle so private evaluation needs no training data
and no network:

    final_submission.zip
      predict.py
      requirements.txt
      checkpoint.pt      weights + preprocessor + encoder context
      src/dlam/*.py

The encoder context is the `encoder_len` hours immediately preceding the
private test window -- i.e. the public validation period, whose covariates are
public but whose labels are not. Target availability is therefore zero there,
which is exactly the `gap=336` regime the model was trained to handle.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dlam.data import (KNOWN_COLS, Preprocessor, _pivot, build_panel,  # noqa: E402
                       cross_series_from_state, load_frames)
from dlam.infer import save_bundle  # noqa: E402
from dlam.models import model_from_blob  # noqa: E402
from dlam.tft import TFTConfig  # noqa: E402

# Every module reachable from predict.py. Keep in sync with the imports in
# src/dlam/infer.py -- a missing one only fails inside the grading sandbox.
PACKAGE_FILES = ["__init__.py", "data.py", "tft.py", "lstm.py", "models.py",
                 "gbm.py", "infer.py"]


def parse_args() -> argparse.Namespace:
    """Parse the source run and output location."""
    p = argparse.ArgumentParser(description="Build final_submission.zip.")
    p.add_argument("--run-name", default=None, help="Single run.")
    p.add_argument("--runs", nargs="+", default=None,
                   help="Ensemble members. Must share split and target mode.")
    p.add_argument("--out-dir", type=Path, default=ROOT / "artifacts" / "final_submission")
    p.add_argument("--model-name", default=None,
                   help="Leaderboard model name; recorded in the bundle metadata.")
    p.add_argument("--gbm", type=Path, default=None,
                   help="Path to a gbm.pkl to blend in (from scripts/gbm_model.py).")
    p.add_argument("--gbm-weight", type=float, default=0.12,
                   help="Weight on the GBM; fitted on the holdout.")
    p.add_argument("--target-window", choices=["test", "validation"], default="test",
                   help="Which window the bundled encoder context is positioned for. "
                        "'test' ends at the last validation hour (labels unavailable, "
                        "the real private-evaluation setting); 'validation' ends at the "
                        "last training hour (labels available) and exists to verify the "
                        "pipeline against a known-good CSV.")
    return p.parse_args()


def main() -> None:
    """Package a trained checkpoint into a runnable submission archive."""
    args = parse_args()
    runs = args.runs or ([args.run_name] if args.run_name else None)
    if not runs:
        raise SystemExit("Pass --run-name or --runs.")

    models, blobs = [], []
    for run in runs:
        blob = torch.load(ROOT / "artifacts" / run / "best.pt",
                          map_location="cpu", weights_only=False)
        models.append(model_from_blob(blob).eval())
        blobs.append(blob)
        print(f"  {run}: epoch {blob['epoch']}, holdout WAPE {blob['val_wape']:.4f}")

    # Members share one preprocessor and one context block, so they must agree
    # on the split and the normalisation mode.
    modes = {(b.get("preprocessor") or {}).get("target_mode", "zscore") for b in blobs}
    splits = {b.get("fit_steps") for b in blobs}
    if len(modes) > 1 or len(splits) > 1:
        raise SystemExit(f"Members disagree: target modes {modes}, fit_steps {splits}.")

    blob = blobs[0]
    cfg = models[0].cfg
    print(f"\n{len(models)} member(s), mean holdout WAPE "
          f"{sum(b['val_wape'] for b in blobs) / len(blobs):.4f}")

    # Rebuild the panel over train + validation covariates. Feature statistics
    # reuse the checkpoint's fitting window so inference matches training.
    train_df, val_input, _ = load_frames(ROOT / "data")
    if args.target_window == "validation":
        val_input = None
    fit_steps = blob.get("fit_steps") or train_df["timestamp"].nunique()
    # The encoder's target history is normalised against the mode the models
    # were trained with; rebuilding under the default would silently rescale it.
    target_mode = modes.pop()
    cross = {cross_series_from_state(b.get("preprocessor") or {}) for b in blobs}
    if len(cross) > 1:
        raise SystemExit(f"Members disagree on cross_series: {cross}.")
    panel = build_panel(train_df, val_input, fit_steps=fit_steps,
                        target_mode=target_mode, cross_series=cross.pop())

    preprocessor = (
        Preprocessor.from_state_dict(blob["preprocessor"])
        if blob.get("preprocessor")
        else panel.preprocessor
    )
    # Checkpoints written before `zone_labels` existed cannot recompute the zone
    # aggregates; the panel's preprocessor holds identical statistics.
    if preprocessor.cross_series and preprocessor.zone_labels is None:
        preprocessor = panel.preprocessor

    # Context = the last encoder_len steps of the panel, i.e. the validation
    # window: covariates known, labels never released.
    enc = cfg.encoder_len
    context_known = panel.known[:, -enc:]
    context_target = panel.target_norm[:, -enc:]
    context_available = panel.target_known[:, -enc:].astype(np.float32)
    context_end = pd.Timestamp(panel.times[-1])

    # Un-imputed covariates for the same window, so inference can interpolate
    # across the join into the forecast window exactly as training did.
    frames = [train_df] if val_input is None else [train_df, val_input]
    combined = pd.concat(frames, ignore_index=True, sort=False)
    context_times = panel.times[-enc:]
    context_raw = _pivot(
        combined[combined["timestamp"].isin(context_times)],
        np.array(preprocessor.series_ids), context_times, KNOWN_COLS,
    )
    print(f"context: {enc} steps ending {context_end}, "
          f"labelled fraction {context_available.mean():.2f} "
          f"(positioned for the {args.target_window} window)")

    gbm_payload = None
    if args.gbm:
        import pickle
        with open(args.gbm, "rb") as fh:
            gbm_payload = pickle.load(fh)
        print(f"blending GBM from {args.gbm} at weight {args.gbm_weight:.2f}")

    out_dir = args.out_dir
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "src" / "dlam").mkdir(parents=True)

    save_bundle(
        out_dir / "checkpoint.pt",
        models,
        preprocessor,
        context_known,
        context_target,
        context_available,
        context_end,
        context_raw=context_raw,
        gbm_weight=args.gbm_weight if gbm_payload else 0.0,
        extra={
            "runs": runs,
            "model_name": args.model_name or runs[0],
            "member_wapes": [float(b["val_wape"]) for b in blobs],
            "epochs": [int(b["epoch"]) for b in blobs],
            "fit_steps": int(fit_steps),
        },
    )

    if gbm_payload is not None:
        shutil.copy(args.gbm, out_dir / "gbm.pkl")

    shutil.copy(ROOT / "submission" / "predict.py", out_dir / "predict.py")
    for name in PACKAGE_FILES:
        shutil.copy(ROOT / "src" / "dlam" / name, out_dir / "src" / "dlam" / name)
    requirements = ["torch>=2.2", "pandas>=2.2", "numpy>=1.26"]
    if gbm_payload is not None:
        # Exact pin: the booster is a pickle, and scikit-learn does not
        # guarantee cross-version unpickling.
        import sklearn
        requirements.append(f"scikit-learn=={sklearn.__version__}")
    (out_dir / "requirements.txt").write_text("\n".join(requirements) + "\n")

    archive = ROOT / "artifacts" / "final_submission.zip"
    archive.unlink(missing_ok=True)
    subprocess.run(
        ["zip", "-r", str(archive), "predict.py", "requirements.txt", "checkpoint.pt", "src"]
        + (["gbm.pkl"] if gbm_payload is not None else []),
        cwd=out_dir, check=True, stdout=subprocess.DEVNULL,
    )
    size_mb = archive.stat().st_size / 1e6
    print(f"\nwrote {archive} ({size_mb:.1f} MB)")
    print("contents:")
    subprocess.run(["unzip", "-l", str(archive)], check=True)


if __name__ == "__main__":
    main()
