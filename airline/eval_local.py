"""Score a trained checkpoint against the classical baselines on identical windows.

Separate from train_local.py so a finished run can be evaluated without
retraining. The baselines are computed on exactly the (series, horizon step)
pairs the model was asked to predict, which is the only way the comparison is
meaningful: the model's windows start ENCODER_LENGTH into the split and are
thinned to one origin per day.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pytorch_forecasting.metrics import QuantileLoss

import train_local as T


def baseline_predictions(panel: pd.DataFrame, index: pd.DataFrame,
                         horizon: int) -> tuple[np.ndarray, dict]:
    """Actuals and baseline forecasts for the windows named by `index`.

    Returns the actuals too so the caller can assert they match the tensors the
    model was scored on; a silent misalignment here would invalidate everything.
    """
    wide = panel.pivot(index=T.TIME_IDX, columns=T.GROUP, values=T.TARGET)
    train_end = int(T.NUM_TIMESTAMPS * T.TRAIN_FRAC)

    # Hour-of-week climatology, fitted strictly on the training region.
    hist = wide.loc[: train_end - 1]
    clim = hist.groupby(hist.index % 168).mean()

    starts = index[T.TIME_IDX].to_numpy()
    series = index[T.GROUP].astype(str).to_numpy()
    steps = np.arange(horizon)
    times = starts[:, None] + steps[None, :]          # (n_windows, horizon)
    cols = wide.columns.get_indexer(series)
    values = wide.to_numpy()

    def gather(t):
        return values[t, cols[:, None]]

    actuals = gather(times)
    return actuals, {
        "lag24": gather(times - 24),
        "lag168": gather(times - 168),
        "hour_of_week_climatology": clim.to_numpy()[times % 168, cols[:, None]],
        "train_mean": np.broadcast_to(
            hist.to_numpy().mean(axis=0)[cols][:, None], times.shape),
    }


def load_checkpoint(cls, path: Path, dataset):
    """Load a checkpoint onto the CPU, whichever device it was trained on.

    `load_from_checkpoint` restores torchmetrics state that remembers its
    original device, so a checkpoint written on a CUDA machine tries to
    initialise CUDA here regardless of `map_location`. Rebuilding the model from
    the dataset and the saved hyperparameters sidesteps that entirely.
    """
    try:
        return cls.load_from_checkpoint(str(path), map_location="cpu")
    except AssertionError:
        state = torch.load(str(path), map_location="cpu", weights_only=False)
        hparams = dict(state["hyper_parameters"])
        for key in ("loss", "logging_metrics", "dataset_parameters"):
            hparams.pop(key, None)
        model = cls.from_dataset(dataset, loss=QuantileLoss(quantiles=T.QUANTILES),
                                 **hparams)
        model.load_state_dict(state["state_dict"])
        return model.eval()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--panel", type=Path, default=T.HERE / "us_wide_tft_panel.csv")
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--csv", type=Path, help="Write the score table here as CSV.")
    args = p.parse_args()

    from pytorch_forecasting import TemporalFusionTransformer

    panel = T.load_panel(args.panel)
    training, validation, test = T.build_datasets(panel)
    dataset = {"val": validation, "test": test}[args.split]
    loader = dataset.to_dataloader(train=False, batch_size=args.batch_size,
                                   num_workers=0)

    model = load_checkpoint(TemporalFusionTransformer, args.checkpoint, training)
    out = model.predict(loader, mode="quantiles", return_y=True,
                        return_index=True, trainer_kwargs=dict(accelerator="cpu"))

    quantiles = out.output.cpu().numpy()
    y = out.y[0].cpu().numpy()
    median = quantiles[..., T.QUANTILES.index(0.5)]

    actuals, baselines = baseline_predictions(panel, out.index, y.shape[1])
    drift = np.abs(actuals - y).max()
    assert drift < 1e-5, f"window alignment is wrong: max |panel - model y| = {drift}"
    print(f"{args.split}: {y.shape[0]:,} windows x {y.shape[1]}h "
          f"({out.index[T.GROUP].nunique()} series, "
          f"{out.index[T.TIME_IDX].nunique()} origins), alignment verified\n")

    rows = {"TFT": T.metrics(y, median, quantiles)}
    for name, pred in baselines.items():
        rows[name] = {k: v for k, v in
                      T.metrics(y, pred, quantiles).items()
                      if not k.startswith("pinball")}

    table = pd.DataFrame(rows).T[["WAPE", "MAE", "RMSE", "SMAPE", "R2"]]
    table = table.sort_values("WAPE")
    print(table.to_string(float_format=lambda v: f"{v:8.4f}"))
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        table.rename_axis("model").round(4).to_csv(args.csv)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
