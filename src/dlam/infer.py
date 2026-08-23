"""Shared inference used by both validation scoring and the final submission.

A submission bundle is a single ``.pt`` file holding the model weights, the
fitted :class:`~dlam.data.Preprocessor`, and an encoder-context block covering
the hours immediately before the forecast window. That makes private-test
inference self-contained: no training CSVs, no network access.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import SERIES, TIME, Preprocessor
from .gbm import design_matrix, n_features
from .models import arch_of, model_from_blob
from .tft import TemporalFusionTransformer, TFTConfig


def save_bundle(
    path: Path,
    models: list,
    preprocessor: Preprocessor,
    context_known: np.ndarray,
    context_target_norm: np.ndarray,
    context_available: np.ndarray,
    context_end: pd.Timestamp,
    context_raw: np.ndarray | None = None,
    gbm_weight: float = 0.0,
    extra: dict | None = None,
) -> None:
    """Write a self-contained inference bundle.

    Args:
        path: destination ``.pt`` file.
        models: trained members whose median forecasts are averaged. They must
            share a preprocessor, so every member has to have been trained on
            the same split and target mode.
        preprocessor: fitted feature statistics.
        context_known: ``[S, encoder_len, K]`` standardised encoder covariates.
        context_target_norm: ``[S, encoder_len]`` normalised target history.
        context_available: ``[S, encoder_len]`` 1 where the target is known.
        context_end: timestamp of the last context step.
        context_raw: ``[S, encoder_len, K]`` *un-imputed* covariates for the
            context window. Lets inference interpolate missing values across
            the join into the forecast window, exactly as training did;
            without it the first ~24 steps fall back to edge values.
        extra: optional metadata recorded alongside the weights.
    """
    torch.save(
        {
            # One entry per ensemble member. `arch` is recorded so each round-
            # trips through the model factory; without it an LSTM member would
            # be rebuilt as a TFT.
            "members": [
                {
                    "state_dict": m.state_dict(),
                    "tft_config": asdict(m.cfg),
                    "arch": arch_of(m),
                }
                for m in models
            ],
            "preprocessor": preprocessor.state_dict(),
            "context_known": context_known.astype(np.float32),
            "context_target_norm": context_target_norm.astype(np.float32),
            "context_available": context_available.astype(np.float32),
            "context_end": str(context_end),
            "context_raw": None if context_raw is None else context_raw.astype(np.float32),
            # Only the weight lives here. The booster ships as a separate
            # `gbm.pkl`, because torch.load unpickles this blob eagerly: an
            # embedded scikit-learn object would make the entire checkpoint
            # unloadable wherever scikit-learn is missing or a different
            # version, taking the neural ensemble down with it.
            "gbm_weight": float(gbm_weight),
            "extra": extra or {},
        },
        path,
    )


def load_bundle(path: Path, device: torch.device) -> tuple[list, Preprocessor, dict]:
    """Load a bundle written by :func:`save_bundle`.

    Accepts single-model bundles written by earlier versions, which stored the
    weights at the top level instead of under ``members``.
    """
    blob = torch.load(path, map_location="cpu", weights_only=False)
    entries = blob.get("members") or [blob]
    models = [model_from_blob(entry).to(device).eval() for entry in entries]
    return models, Preprocessor.from_state_dict(blob["preprocessor"]), blob


@torch.no_grad()
def forecast(
    models,
    preprocessor: Preprocessor,
    future: pd.DataFrame,
    forecast_index: pd.DataFrame,
    context_known: np.ndarray,
    context_target_norm: np.ndarray,
    context_available: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
    context_raw: np.ndarray | None = None,
) -> pd.DataFrame:
    """Predict every row of ``forecast_index``.

    The horizon is covered in ``decoder_len``-sized blocks. When the index is
    longer than one block, each block's median forecast is fed back as target
    history for the next one, so arbitrary horizons are supported.

    Args:
        models: one model, or a list of members whose forecasts are averaged.
        preprocessor: fitted feature statistics.
        future: covariate rows spanning the forecast window.
        forecast_index: the ``series_id``/``timestamp`` pairs to predict.
        context_known: ``[S, encoder_len, K]`` encoder covariates.
        context_target_norm: ``[S, encoder_len]`` normalised target history.
        context_available: ``[S, encoder_len]`` target availability flags.
        device: torch device.
        batch_size: series processed per forward pass.
        context_raw: optional un-imputed covariates preceding the window, so
            gap interpolation matches training at the window boundary.

    Returns:
        A frame with columns ``series_id``, ``timestamp``, ``prediction``.
    """
    if not isinstance(models, (list, tuple)):
        models = [models]
    reference = models[0]
    enc_len = reference.cfg.encoder_len
    dec_len = reference.cfg.decoder_len
    if any(m.cfg.encoder_len != enc_len or m.cfg.decoder_len != dec_len for m in models):
        raise ValueError("Ensemble members must share encoder and decoder lengths.")
    series_ids = list(preprocessor.series_ids)
    n_series = len(series_ids)

    future_known = preprocessor.transform_known(future, prefix_raw=context_raw)
    future_times = np.sort(future[TIME].unique())
    horizon = len(future_times)

    static = torch.from_numpy(preprocessor.static_real).to(device)
    target_mu = torch.from_numpy(preprocessor.target_mu).to(device)
    target_sd = torch.from_numpy(preprocessor.target_sd).to(device)
    # Offsets must follow the mode the model was trained under.
    offsets = torch.from_numpy(preprocessor.offsets_for(future_times)).to(device)
    median_idx = reference.cfg.quantiles.index(0.5)

    enc_known = torch.from_numpy(context_known.copy()).to(device)
    enc_target = torch.from_numpy(context_target_norm.copy()).to(device)
    enc_avail = torch.from_numpy(context_available.copy()).to(device)
    all_known = torch.from_numpy(future_known).to(device)

    predictions = torch.zeros(n_series, horizon, device=device)

    for start in range(0, horizon, dec_len):
        end = min(start + dec_len, horizon)
        block = all_known[:, start:end]
        if block.shape[1] < dec_len:  # pad a short final block, then trim
            pad = block[:, -1:].expand(-1, dec_len - block.shape[1], -1)
            block = torch.cat([block, pad], dim=1)

        block_offset = offsets[:, start:end]
        if block_offset.shape[1] < dec_len:
            pad = block_offset[:, -1:].expand(-1, dec_len - block_offset.shape[1])
            block_offset = torch.cat([block_offset, pad], dim=1)

        block_out = torch.zeros(n_series, dec_len, device=device)
        for lo in range(0, n_series, batch_size):
            hi = min(lo + batch_size, n_series)
            known = torch.cat([enc_known[lo:hi], block[lo:hi]], dim=1)
            observed = torch.stack([enc_target[lo:hi], enc_avail[lo:hi]], dim=-1)
            idx = torch.arange(lo, hi, device=device)
            # Average the members' median forecasts. WAPE is linear in the
            # errors, so averaging cannot be worse in expectation than the
            # mean of the members' individual scores.
            stacked = torch.stack([
                m(known, observed, static[lo:hi], idx)["prediction"][..., median_idx]
                for m in models
            ])
            pred = stacked.mean(dim=0)
            block_out[lo:hi] = pred * target_sd[lo:hi, None] + block_offset[lo:hi]

        # The load index is strictly positive, so clamp away the rare negative
        # forecast. Measured effect on holdout metrics is nil (15 of 96,768
        # points), but it costs nothing and guards MAPE against a near-zero
        # denominator on an unseen window.
        predictions[:, start:end] = block_out[:, : end - start].clamp_min(0.0)

        # Roll the context forward for any subsequent block.
        if end < horizon:
            step = end - start
            fresh_norm = (
                block_out[:, :step] - block_offset[:, :step]
            ) / target_sd[:, None]
            enc_known = torch.cat([enc_known[:, step:], all_known[:, start:end]], dim=1)
            enc_target = torch.cat([enc_target[:, step:], fresh_norm], dim=1)
            enc_avail = torch.cat(
                [enc_avail[:, step:], torch.ones(n_series, step, device=device)], dim=1
            )

    frame = pd.DataFrame(
        {
            SERIES: np.repeat(series_ids, horizon),
            TIME: np.tile(future_times, n_series),
            "prediction": predictions.float().cpu().numpy().ravel(),
        }
    )

    wanted = forecast_index[[SERIES, TIME]].copy()
    result = wanted.merge(frame, on=[SERIES, TIME], how="left")
    if result["prediction"].isna().any():
        missing = int(result["prediction"].isna().sum())
        raise ValueError(f"{missing} forecast-index rows received no prediction.")
    return result


@torch.no_grad()
def gbm_forecast(
    gbm_blob: dict,
    preprocessor: Preprocessor,
    future: pd.DataFrame,
    forecast_index: pd.DataFrame,
    context_known: np.ndarray,
    context_raw: np.ndarray | None = None,
) -> np.ndarray:
    """Predict the forecast window with the bundled gradient-boosting model.

    The context block is prepended before featurising so the centred rolling
    means see real history rather than edge padding at the window start —
    the same reason the neural path carries `context_raw`.

    Returns:
        Predictions aligned to ``forecast_index`` row order.
    """
    known_future = preprocessor.transform_known(future, prefix_raw=context_raw)
    full = np.concatenate([context_known, known_future], axis=1)
    horizon = np.arange(context_known.shape[1], full.shape[1])

    expected = n_features(full.shape[2], gbm_blob["cov_windows"])
    actual = getattr(gbm_blob["model"], "n_features_in_", expected)
    if expected != actual:
        raise ValueError(
            f"GBM expects {actual} features but the panel yields {expected}; "
            "the booster and the feature pipeline are out of sync."
        )

    matrix = design_matrix(full, horizon, preprocessor.known_names, gbm_blob["cov_windows"])
    flat = np.clip(gbm_blob["model"].predict(matrix), 0.0, None)

    times = np.sort(future[TIME].unique())
    frame = pd.DataFrame({
        SERIES: np.repeat(list(preprocessor.series_ids), len(times)),
        TIME: np.tile(times, len(preprocessor.series_ids)),
        "gbm": flat,
    })
    merged = forecast_index[[SERIES, TIME]].merge(frame, on=[SERIES, TIME], how="left")
    if merged["gbm"].isna().any():
        raise ValueError("GBM produced no prediction for some forecast-index rows.")
    return merged["gbm"].to_numpy()
