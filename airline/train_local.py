"""Train the airline TFT locally, without Colab, Drive or notebook widgets.

Ports the pipeline from `train_tft_us_wide_ensemble.ipynb` so it can run
unattended in a terminal. Three deliberate differences from the notebook as it
was first written:

* The trainer honours the declared `max_epochs` and gradient clipping. The
  notebook hard-coded one epoch, which is why every previously reported figure
  showed a near-zero R2.
* Evaluation uses every forecast origin in the split, thinned to one per day,
  instead of `predict=True`'s single terminal window per airport. One origin
  gives 96 windows whose score describes a particular day rather than the
  model; bootstrapping the old R2 over airports gave +-0.018.
* WAPE is reported alongside the rest so the result is comparable with the
  benchmark dataset. MAPE is retained but is uninformative on a target that is
  frequently zero.

Usage:
    python airline/train_local.py --seeds 1 --epochs 50
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent

TARGET = "delay_rate"
GROUP = "series_id"
TIME_IDX = "time_idx"
NUM_SERIES = 96
NUM_TIMESTAMPS = 4320
ENCODER_LENGTH = 168
FORECAST_HORIZON = 24
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15
QUANTILES = [0.1, 0.5, 0.9]
ORIGIN_STRIDE = 24  # one forecast origin per day

HP = {
    "hidden_size": 16,
    "attention_head_size": 2,
    "dropout": 0.1,
    "hidden_continuous_size": 8,
    "learning_rate": 0.03,
    "gradient_clip_val": 0.1,
}

CLIMATOLOGY = "how_climatology"  # per-series hour-of-week mean, fitted on train
CYCLICAL = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "day_of_month_sin",
            "day_of_month_cos", "day_of_year_sin", "day_of_year_cos",
            "week_of_year_sin", "week_of_year_cos", "month_sin", "month_cos",
            CLIMATOLOGY]
BOOL_KNOWN = ["is_weekend", "is_month_start", "is_month_end", "is_quarter_start",
              "is_quarter_end", "is_us_federal_holiday",
              "is_day_before_or_after_us_holiday"]
OBSERVED_REAL = ["total_flights", "eligible_flights", "delayed_flights"]
OBSERVED_CAT = ["has_scheduled_flights", "low_volume_observation"]
STATIC_REAL = ["mean_scheduled_volume", "mean_daily_volume", "active_day_fraction",
               "flight_volume_share", "log_mean_scheduled_volume"]


def parse_args() -> argparse.Namespace:
    """Parse run settings."""
    p = argparse.ArgumentParser(description="Train the airline TFT locally.")
    p.add_argument("--seeds", type=int, nargs="+", default=[1])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=512)
    # Dataloader workers deadlock against MPS on macOS: the process enters an
    # uninterruptible wait after a few dozen steps. Loading in the main process
    # is slower per step but actually finishes.
    p.add_argument("--num-workers", type=int, default=0)
    # Measured on an M1 Ultra: MPS runs this model 8x slower than CPU
    # (8.7 s/step against 1.1 s at batch 512). The network is tiny and built
    # from many small operations, so kernel-launch overhead dominates and the
    # GPU never gets to work.
    p.add_argument("--device", default="cpu", choices=["cpu", "auto", "mps"])
    p.add_argument("--train-stride", type=int, default=1,
                   help="Keep every Nth training origin. The panel yields 290k "
                        "windows at stride 1, which overlap almost entirely; "
                        "thinning trades little signal for a large speed-up.")
    # Model hyperparameters. Defaults live in HP; these override it so a sweep
    # does not need an edit to the source.
    p.add_argument("--hidden-size", type=int)
    p.add_argument("--hidden-continuous-size", type=int)
    p.add_argument("--lr", type=float, dest="learning_rate")
    p.add_argument("--gradient-clip-val", type=float)
    p.add_argument("--dropout", type=float)
    p.add_argument("--panel", type=Path, default=HERE / "us_wide_tft_panel.csv")
    p.add_argument("--out", type=Path, default=HERE / "training_local")
    return p.parse_args()


def load_panel(path: Path) -> pd.DataFrame:
    """Load the panel, extracting it from the shipped zip on first use."""
    if not path.exists():
        archive = HERE / "data engineering" / "us_wide_tft_panel.zip"
        if not archive.exists():
            raise FileNotFoundError(f"Neither {path} nor {archive} is present.")
        print(f"extracting {archive.name} ...", flush=True)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(path.parent)

    panel = pd.read_csv(path, parse_dates=["timestamp"])
    if panel[GROUP].nunique() != NUM_SERIES:
        raise ValueError(f"Expected {NUM_SERIES} series, found {panel[GROUP].nunique()}.")
    lengths = panel.groupby(GROUP).size()
    if not (lengths == NUM_TIMESTAMPS).all():
        raise ValueError("Series lengths are not uniform.")

    # Dtypes the TimeSeriesDataSet expects: categoricals as strings, the rest float.
    panel[GROUP] = panel[GROUP].astype(str)
    panel[TIME_IDX] = panel[TIME_IDX].astype(int)
    panel["airport_rank"] = panel["airport_rank"].astype(str)
    panel = add_climatology(panel)
    for column in STATIC_REAL + CYCLICAL + OBSERVED_REAL + [TARGET]:
        panel[column] = panel[column].astype(float)
    for column in BOOL_KNOWN + OBSERVED_CAT:
        panel[column] = panel[column].astype(str)
    print(f"panel: {len(panel):,} rows x {len(panel.columns)} columns", flush=True)
    return panel


def add_climatology(panel: pd.DataFrame) -> pd.DataFrame:
    """Attach each series' hour-of-week mean target as a known-future feature.

    The hour-of-week climatology is the strongest classical baseline on this
    panel, and the model had no way to see it: the only seasonality inputs were
    generic hour/day-of-week sinusoids, so every airport's weekly profile had to
    be re-learned through the LSTM. Handing it over as an input is the same move
    that worked on the DLAM panel.

    Fitted strictly on the training region, so it leaks nothing into validation
    or test. It depends only on `time_idx % 168`, hence it is known for every
    future timestamp.
    """
    train_end = int(NUM_TIMESTAMPS * TRAIN_FRAC)
    hour_of_week = panel[TIME_IDX] % 168
    history = panel[panel[TIME_IDX] < train_end]
    profile = history.groupby([history[GROUP], hour_of_week[history.index]])[TARGET].mean()

    keys = pd.MultiIndex.from_arrays([panel[GROUP], hour_of_week])
    values = profile.reindex(keys).to_numpy()
    # A series with no observation at some hour-of-week falls back to its own
    # training mean rather than to a global constant.
    fallback = panel[GROUP].map(history.groupby(GROUP)[TARGET].mean()).to_numpy()
    panel[CLIMATOLOGY] = np.where(np.isnan(values), fallback, values)
    return panel


def thin_origins(dataset, stride: int):
    """Keep every `stride`-th forecast origin, dropping the rest."""
    times = dataset.index["time"]
    dataset.index = dataset.index[times % stride == times.min() % stride].reset_index(drop=True)
    return dataset


def build_datasets(panel: pd.DataFrame, train_stride: int = 1):
    """Training, validation and test datasets under a rolling-origin protocol."""
    from pytorch_forecasting import TimeSeriesDataSet
    from pytorch_forecasting.data import GroupNormalizer

    train_end = int(NUM_TIMESTAMPS * TRAIN_FRAC)
    val_end = int(NUM_TIMESTAMPS * (TRAIN_FRAC + VAL_FRAC))
    cutoff = train_end - FORECAST_HORIZON
    print(f"splits: train [0,{train_end})  val [{train_end},{val_end})  "
          f"test [{val_end},{NUM_TIMESTAMPS})", flush=True)

    training = TimeSeriesDataSet(
        panel[panel[TIME_IDX] <= cutoff],
        time_idx=TIME_IDX,
        target=TARGET,
        group_ids=[GROUP],
        min_encoder_length=ENCODER_LENGTH // 2,
        max_encoder_length=ENCODER_LENGTH,
        min_prediction_length=1,
        max_prediction_length=FORECAST_HORIZON,
        static_categoricals=[GROUP, "airport_rank"],
        static_reals=STATIC_REAL,
        time_varying_known_categoricals=BOOL_KNOWN,
        time_varying_known_reals=CYCLICAL,
        time_varying_unknown_categoricals=OBSERVED_CAT,
        time_varying_unknown_reals=OBSERVED_REAL + [TARGET],
        target_normalizer=GroupNormalizer(groups=[GROUP], transformation=None),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
        allow_missing_timesteps=False,
    )

    if train_stride > 1:
        training = thin_origins(training, train_stride)

    # Evaluation windows must all be FORECAST_HORIZON long. The training set
    # allows short decoders (min_prediction_length=1) and from_dataset inherits
    # that, so the final origin of the panel yields a 23-step window that
    # predict() cannot concatenate with the 24-step ones.
    validation = thin_origins(
        TimeSeriesDataSet.from_dataset(
            training, panel[panel[TIME_IDX] < val_end],
            min_prediction_idx=train_end, min_prediction_length=FORECAST_HORIZON,
            stop_randomization=True,
        ), ORIGIN_STRIDE)
    test = thin_origins(
        TimeSeriesDataSet.from_dataset(
            training, panel, min_prediction_idx=val_end,
            min_prediction_length=FORECAST_HORIZON, stop_randomization=True,
        ), ORIGIN_STRIDE)

    for name, ds in (("train", training), ("val", validation), ("test", test)):
        origins = ds.index["time"].nunique()
        print(f"  {name:5s} {len(ds):>7,} windows  ({origins} origins)", flush=True)
    return training, validation, test


def metrics(y_true: np.ndarray, median: np.ndarray, quantiles: np.ndarray) -> dict:
    """Point and probabilistic scores, including WAPE for cross-dataset comparison."""
    t, p = y_true.flatten(), median.flatten()
    denom = max(np.sum(np.abs(t)), 1e-9)
    ss_tot = np.sum((t - t.mean()) ** 2)
    out = {
        "MAE": float(np.mean(np.abs(t - p))),
        "RMSE": float(np.sqrt(np.mean((t - p) ** 2))),
        "WAPE": float(np.sum(np.abs(t - p)) / denom * 100),
        "SMAPE": float(np.mean(2 * np.abs(t - p) /
                               np.maximum(np.abs(t) + np.abs(p), 1e-6)) * 100),
        "R2": float(1 - np.sum((t - p) ** 2) / ss_tot) if ss_tot > 0 else float("nan"),
    }
    for i, q in enumerate(QUANTILES):
        diff = t - quantiles[..., i].flatten()
        out[f"pinball_q{q}"] = float(np.mean(np.maximum(q * diff, (q - 1) * diff)))
    return out


def main() -> None:
    """Train one model per seed, then score the seeds and their ensemble."""
    args = parse_args()
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger
    from pytorch_forecasting import TemporalFusionTransformer
    from pytorch_forecasting.metrics import QuantileLoss

    for key in ("hidden_size", "hidden_continuous_size", "learning_rate",
                "gradient_clip_val", "dropout"):
        if getattr(args, key) is not None:
            HP[key] = getattr(args, key)
    print(f"hyperparameters: {HP}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    panel = load_panel(args.panel)
    training, validation, test = build_datasets(panel, args.train_stride)

    loaders = dict(
        train=training.to_dataloader(train=True, batch_size=args.batch_size,
                                     num_workers=args.num_workers),
        val=validation.to_dataloader(train=False, batch_size=args.batch_size * 2,
                                     num_workers=args.num_workers),
        test=test.to_dataloader(train=False, batch_size=args.batch_size * 2,
                                num_workers=args.num_workers),
    )
    print(f"steps per epoch: {len(loaders['train']):,}\n", flush=True)

    results = {}
    for seed in args.seeds:
        print(f"{'=' * 60}\nseed {seed}\n{'=' * 60}", flush=True)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        pl.seed_everything(seed, workers=True)

        model = TemporalFusionTransformer.from_dataset(
            training,
            learning_rate=HP["learning_rate"],
            hidden_size=HP["hidden_size"],
            attention_head_size=HP["attention_head_size"],
            dropout=HP["dropout"],
            hidden_continuous_size=HP["hidden_continuous_size"],
            loss=QuantileLoss(quantiles=QUANTILES),
            log_interval=50,
            optimizer="ranger",
            reduce_on_plateau_patience=4,
        )
        ckpt_dir = args.out / "checkpoints" / f"seed_{seed}"
        checkpoint = ModelCheckpoint(dirpath=str(ckpt_dir), filename="best",
                                     monitor="val_loss", mode="min", save_top_k=1)
        trainer = pl.Trainer(
            max_epochs=args.epochs,
            accelerator=args.device,
            devices=1,
            gradient_clip_val=HP["gradient_clip_val"],
            callbacks=[EarlyStopping(monitor="val_loss", patience=args.patience,
                                     mode="min"), checkpoint],
            logger=CSVLogger(save_dir=str(args.out), name=f"logs_seed_{seed}"),
            enable_progress_bar=False,
            log_every_n_steps=50,
        )
        started = time.time()
        trainer.fit(model, train_dataloaders=loaders["train"],
                    val_dataloaders=loaders["val"])
        best = TemporalFusionTransformer.load_from_checkpoint(checkpoint.best_model_path)
        results[seed] = {
            "model": best,
            "path": checkpoint.best_model_path,
            "val_loss": float(checkpoint.best_model_score),
            "epochs_run": trainer.current_epoch,
            "minutes": round((time.time() - started) / 60, 1),
        }
        print(f"seed {seed}: val_loss {results[seed]['val_loss']:.5f} after "
              f"{trainer.current_epoch} epochs ({results[seed]['minutes']} min)\n",
              flush=True)

    # --- evaluation -------------------------------------------------------
    print(f"{'=' * 60}\nevaluating on the test split\n{'=' * 60}", flush=True)
    stack, actuals, index = [], None, None
    for seed in args.seeds:
        out = results[seed]["model"].predict(
            loaders["test"], mode="quantiles",
            return_x=True, return_y=True, return_index=True)
        stack.append(out.output.cpu().numpy())
        if actuals is None:
            actuals, index = out.y[0].cpu().numpy(), out.index
    stack = np.stack(stack)
    median_idx = QUANTILES.index(0.5)

    rows = {}
    for i, seed in enumerate(args.seeds):
        rows[f"seed_{seed}"] = metrics(actuals, stack[i][..., median_idx], stack[i])
    ensemble = stack.mean(axis=0)
    rows["ensemble_mean"] = metrics(actuals, ensemble[..., median_idx], ensemble)

    table = pd.DataFrame(rows).T
    print(table.round(5).to_string(), flush=True)
    table.to_csv(args.out / "evaluation_metrics.csv")

    pd.DataFrame({
        GROUP: np.repeat(index[GROUP].values, actuals.shape[1]),
        "horizon_step": np.tile(np.arange(1, actuals.shape[1] + 1), len(actuals)),
        "actual": actuals.flatten(),
        "ensemble_median": ensemble[..., median_idx].flatten(),
    }).to_csv(args.out / "ensemble_predictions.csv", index=False)

    summary = {
        "config": {"hyperparameters": HP, "quantiles": QUANTILES,
                   "encoder_length": ENCODER_LENGTH,
                   "forecast_horizon": FORECAST_HORIZON,
                   "origin_stride": ORIGIN_STRIDE, "seeds": args.seeds,
                   "max_epochs": args.epochs, "batch_size": args.batch_size},
        "runs": {s: {k: v for k, v in r.items() if k != "model"}
                 for s, r in results.items()},
        "metrics": table.round(6).to_dict(orient="index"),
        "test_windows": int(len(actuals)),
        "test_origins": int(index["time"].nunique()),
    }
    if len(args.seeds) > 1:
        summary["seed_disagreement_mean"] = float(
            stack[..., median_idx].std(axis=0).mean())
    (args.out / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nwrote {args.out}/evaluation_metrics.csv and run_summary.json", flush=True)


if __name__ == "__main__":
    main()
