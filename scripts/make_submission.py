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


# The second dataset's code, documentation and run outputs. Nothing here is
# imported by predict.py; it travels under src/ because the brief puts
# additional code there, and the panel CSV itself is left out at 153 MB.
AIRLINE_FILES = ["README.md", "RESULTS.md", "REPORT_RESULTS_SECTION.md",
                 "train_local.py", "eval_local.py",
                 "us_wide_tft_feature_engineering.ipynb",
                 "train_tft_us_wide_ensemble.ipynb"]
AIRLINE_TREES = ["results"]
# Training runs whose Lightning logs are packaged, read from where each run
# wrote them rather than from a second copy kept in the repository.
AIRLINE_RUNS = ["training", "training_local", "training_local_d16",
                "training_local_d64", "training_local_d64_clim_lr3e3",
                "training_local_fast"]


def copy_extras(out_dir: Path) -> None:
    """Add the additional dataset under src/, and the report at the root."""
    airline = out_dir / "src" / "airline"
    airline.mkdir(parents=True)
    for name in AIRLINE_FILES:
        source = ROOT / "airline" / name
        if source.exists():
            shutil.copy(source, airline / name)
        else:
            print(f"  warning: airline/{name} is missing, not packaged")
    for name in AIRLINE_TREES:
        source = ROOT / "airline" / name
        if source.is_dir():
            shutil.copytree(source, airline / name)
    for run in AIRLINE_RUNS:
        for seed_logs in sorted((ROOT / "airline" / run).glob("logs_seed_*")):
            shutil.copytree(seed_logs, airline / "logs" / run / seed_logs.name)
    shutil.copy(ROOT / "airline" / "data engineering" / "us_wide_tft_panel.zip",
                airline / "us_wide_tft_panel.zip")

    # The report is written in LaTeX and compiled elsewhere; ship the PDF if one
    # has been built, and say so plainly if not, rather than shipping silence.
    report = ROOT / "report" / "report.pdf"
    if report.exists():
        shutil.copy(report, out_dir / "report.pdf")
    else:
        print("  warning: report/report.pdf is missing -- compile report.tex "
              "and add it to the archive root before submitting")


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

    # No encoder context is bundled. The rules forbid carrying public validation
    # covariates into the private test period, and shipping training covariates
    # would be the same trick one window earlier. At inference the encoder is
    # fed the forecast window's own covariates instead, which costs 1.2% WAPE on
    # the internal holdout (0.1192 -> 0.1206) against 27% for an empty context.
    enc = cfg.encoder_len
    context_end = pd.Timestamp(panel.times[-1])
    print(f"encoder context: none bundled; inference uses the forecast window "
          f"itself ({enc} steps)")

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
        context_end,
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
        shutil.copy(args.gbm, out_dir / "src" / "dlam" / "gbm.pkl")

    copy_extras(out_dir)

    shutil.copy(ROOT / "submission" / "predict.py", out_dir / "predict.py")
    for name in PACKAGE_FILES:
        shutil.copy(ROOT / "src" / "dlam" / name, out_dir / "src" / "dlam" / name)
    # Every dependency is pinned to the version this archive was built and
    # verified against, rather than a floor. The booster is a pickle, so
    # scikit-learn has to match; the rest are pinned for the same reason the
    # assignment asks for reproducibility. A clean install of these exact
    # versions was confirmed to reproduce the submitted predictions.
    import numpy
    import pandas
    import sklearn
    requirements = [
        f"torch=={torch.__version__.split('+')[0]}",
        f"pandas=={pandas.__version__}",
        f"numpy=={numpy.__version__}",
    ]
    if gbm_payload is not None:
        requirements.append(f"scikit-learn=={sklearn.__version__}")
    # requirements.txt cannot constrain the interpreter, and the pinned torch
    # has no wheels below Python 3.10, so the tested version is stated in a
    # comment for whoever creates the environment.
    header = (
        "# Verified on Python 3.12 and 3.13, which produce identical output.\n"
        "# The pinned torch has no wheels below Python 3.10; on 3.9 the archive\n"
        "# still runs with torch 2.8 and scikit-learn 1.6, matching to 8e-6, but\n"
        "# that combination is untested as a whole and not recommended.\n"
    )
    (out_dir / "requirements.txt").write_text(header + "\n".join(requirements) + "\n")

    archive = ROOT / "artifacts" / "final_submission.zip"
    archive.unlink(missing_ok=True)
    subprocess.run(
        ["zip", "-r", str(archive), "predict.py", "requirements.txt",
         "checkpoint.pt", "src"] + (["report.pdf"] if (out_dir / "report.pdf").exists() else []),
        cwd=out_dir, check=True, stdout=subprocess.DEVNULL,
    )
    size_mb = archive.stat().st_size / 1e6
    print(f"\nwrote {archive} ({size_mb:.1f} MB)")
    print("contents:")
    subprocess.run(["unzip", "-l", str(archive)], check=True)


if __name__ == "__main__":
    main()
