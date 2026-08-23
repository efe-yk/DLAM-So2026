"""Inference entrypoint for private evaluation.

Run as:

    python predict.py --input_dir /data/input \
        --output_file /output/predictions.csv \
        --checkpoint /submission/checkpoint.pt

The checkpoint is a self-contained bundle: model weights, the fitted
preprocessor (feature statistics, per-series target mean/std, hour-of-week
climatology) and an encoder context block covering the hours immediately
before the forecast window. No training data and no network access required.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from dlam.infer import forecast, gbm_forecast, load_bundle  # noqa: E402

TIME = "timestamp"
SERIES = "series_id"


def find_file(input_dir: Path, names: list[str]) -> Path:
    """Return the first existing candidate file, else raise."""
    for name in names:
        candidate = input_dir / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Expected one of {', '.join(names)} in {input_dir}.")


def validate_inputs(
    covariates: pd.DataFrame,
    forecast_index: pd.DataFrame,
    preprocessor,
    context_end: str,
) -> None:
    """Fail loudly on any mismatch with what the bundle was built for.

    Private evaluation runs unattended, so a silent mismatch would surface as
    quietly wrong numbers rather than an error. Every assumption the bundle
    makes about the input is checked here instead.
    """
    from dlam.data import KNOWN_COLS

    missing_cols = [c for c in KNOWN_COLS if c not in covariates.columns]
    if missing_cols:
        raise ValueError(f"Input is missing required covariates: {missing_cols}")

    expected = set(preprocessor.series_ids)
    supplied = set(covariates[SERIES].unique())
    if supplied != expected:
        only_theirs = sorted(supplied - expected)[:5]
        only_ours = sorted(expected - supplied)[:5]
        raise ValueError(
            f"Series mismatch: input has {len(supplied)} series, the checkpoint "
            f"was fitted on {len(expected)}. Unknown to the model: {only_theirs}. "
            f"Absent from the input: {only_ours}."
        )

    horizon_start = forecast_index[TIME].min()
    gap = (horizon_start - pd.Timestamp(context_end)) / pd.Timedelta(hours=1)
    if gap != 1:
        print(
            f"  note: forecast starts {gap:.0f}h after the bundled context ends "
            f"(expected 1h). The model was trained with randomised label "
            f"blackouts, so it tolerates this, but accuracy may differ."
        )

    per_series = forecast_index.groupby(SERIES).size()
    if per_series.nunique() != 1:
        raise ValueError(
            f"Forecast index is ragged: {per_series.min()}-{per_series.max()} "
            "rows per series. Expected the same horizon for every series."
        )
    print(f"  {len(expected)} series x {per_series.iloc[0]} steps to predict")


def parse_args() -> argparse.Namespace:
    """Parse the evaluation harness arguments."""
    parser = argparse.ArgumentParser(description="Generate private test predictions.")
    parser.add_argument("--input_dir", required=True, type=Path)
    parser.add_argument("--output_file", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    """Load the bundle, forecast every forecast-index row, write the CSV."""
    args = parse_args()
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Missing checkpoint: {args.checkpoint}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, preprocessor, blob = load_bundle(args.checkpoint, device)
    print(f"loaded {len(models)} ensemble member(s) on {device}")

    index_path = find_file(
        args.input_dir, ["forecast_index_test.csv", "forecast_index_validation.csv"]
    )
    covariate_path = find_file(
        args.input_dir, ["test_input.csv", "validation_input.csv"]
    )
    forecast_index = pd.read_csv(index_path, parse_dates=[TIME])
    covariates = pd.read_csv(covariate_path, parse_dates=[TIME])

    validate_inputs(covariates, forecast_index, preprocessor, blob["context_end"])

    horizon_start = forecast_index[TIME].min()
    future = covariates[covariates[TIME] >= horizon_start]
    history = covariates[covariates[TIME] < horizon_start]

    encoder_len = models[0].cfg.encoder_len
    context_known = blob["context_known"]
    context_target = blob["context_target_norm"]
    context_available = blob["context_available"]
    context_raw = blob.get("context_raw")

    # If the harness supplies covariate history before the forecast window,
    # prefer it over the bundled block. Targets are unavailable either way.
    if history[TIME].nunique() >= encoder_len:
        keep = sorted(history[TIME].unique())[-encoder_len:]
        recent = history[history[TIME].isin(keep)]
        context_known = preprocessor.transform_known(recent)
        context_raw = None
        context_target = context_target * 0.0
        context_available = context_available * 0.0
        print(f"using {encoder_len} history steps from {covariate_path.name}")
    else:
        print(f"using bundled encoder context ending {blob['context_end']}")

    predictions = forecast(
        models,
        preprocessor,
        future,
        forecast_index,
        context_known,
        context_target,
        context_available,
        device,
        context_raw=context_raw,
    )

    # Optional gradient-boosting blend. Worth ~0.09 WAPE on the public
    # validation window, but it pulls in scikit-learn and a pickled booster —
    # if either fails to load here we fall back to the neural ensemble alone
    # rather than risk producing nothing at all.
    weight = float(blob.get("gbm_weight") or 0.0)
    # Bundled inside the package directory so the archive root holds exactly
    # the four entries the submission format names.
    gbm_path = Path(__file__).resolve().parent / "src" / "dlam" / "gbm.pkl"
    if weight > 0 and not gbm_path.exists():
        # A silent degradation here would cost ~0.095 WAPE with nothing in the
        # log to explain it, so say so rather than quietly dropping the blend.
        print(f"WARNING: {gbm_path.name} not found beside the package; "
              f"predicting with the neural ensemble alone.")
    if weight > 0 and gbm_path.exists():
        try:
            import pickle

            with open(gbm_path, "rb") as fh:
                gbm_blob = pickle.load(fh)
            gbm_pred = gbm_forecast(
                gbm_blob, preprocessor, future, forecast_index,
                context_known, context_raw,
            )
            blended = (1.0 - weight) * predictions["prediction"].to_numpy() \
                + weight * gbm_pred
            predictions["prediction"] = blended.clip(min=0.0)
            print(f"blended GBM at weight {weight:.2f}")
        except Exception as exc:  # noqa: BLE001 - any failure must degrade, not abort
            print(f"WARNING: GBM blend unavailable ({type(exc).__name__}: {exc}); "
                  "falling back to the neural ensemble alone.")

    if len(predictions) != len(forecast_index):
        raise ValueError(
            f"Produced {len(predictions)} rows for {len(forecast_index)} index rows."
        )

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output_file, index=False)
    print(f"wrote {len(predictions)} predictions to {args.output_file}")


if __name__ == "__main__":
    main()
