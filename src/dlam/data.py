"""Data loading, feature engineering and windowing for the TFT.

The benchmark panel is perfectly regular -- 96 series on a contiguous hourly
grid -- so everything is held as dense ``[n_series, n_steps, n_features]``
arrays rather than a long dataframe. That makes window sampling a pure slice
operation and keeps the whole panel in memory (a few tens of MB).

Feature roles follow the TFT taxonomy (Lim et al., 2021):

* **static**      -- constant per series: series embedding, ``nominal_capacity``,
  ``zone_sin``, ``zone_cos``.
* **known**       -- available for every future timestamp, so usable by the
  decoder. Every covariate shipped in ``validation_input.csv`` is known, plus
  calendar terms, missingness masks and a per-series hour-of-week climatology.
* **observed**    -- only available in the past: the target itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Covariates that carry injected missingness (~4.5%, missing-completely-at-random).
MISSING_COLS = [
    "demand_forecast",
    "staffing_forecast",
    "upstream_quality_forecast",
    "shock_risk",
    "unit_reliability_forecast",
    "queue_pressure_forecast",
    "network_pressure_forecast",
    "event_load_forecast",
    "service_irregularity_risk_forecast",
    "throughput_disruption_risk_forecast",
]

# Covariates supplied for the forecast window, hence usable by the decoder.
KNOWN_COLS = [
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "trend",
    "workload_intensity",
    "demand_forecast",
    "staffing_forecast",
    "upstream_quality_forecast",
    "promotion_intensity",
    "shock_risk",
    "maintenance_known",
    "unit_reliability_forecast",
    "queue_pressure_forecast",
    "network_pressure_forecast",
    "event_load_forecast",
    "service_irregularity_risk_forecast",
    "throughput_disruption_risk_forecast",
]

STATIC_COLS = ["nominal_capacity", "zone_sin", "zone_cos"]

# Covariates aggregated across series to give each unit a view of the wider
# system. Chosen as the strongest target correlates.
CROSS_SERIES_COLS = [
    "queue_pressure_forecast",
    "network_pressure_forecast",
    "workload_intensity",
    "shock_risk",
]


def cross_series_from_state(prep_state: dict) -> bool:
    """Infer whether cross-series features were used, from the recorded names.

    More reliable than reading a stored flag: checkpoints written before the
    flag existed still name their features correctly, and the names are what
    the model was actually trained on.
    """
    names = prep_state.get("known_names") or []
    return any(str(n).startswith("system_") for n in names)


def static_frame_zone(history: pd.DataFrame, series_ids: np.ndarray) -> np.ndarray:
    """Group series into zones from their (constant) zone coordinates."""
    zones = history.groupby(SERIES)[["zone_sin", "zone_cos"]].first().reindex(series_ids)
    rounded = np.round(zones.to_numpy(dtype=np.float64), 6)
    _, labels = np.unique(rounded, axis=0, return_inverse=True)
    return labels

TARGET = "target"
SERIES = "series_id"
TIME = "timestamp"


@dataclass
class Preprocessor:
    """All state fitted on training data, needed to featurise unseen windows.

    Bundled into ``checkpoint.pt`` so private-test inference needs nothing but
    the checkpoint and the supplied input directory -- no training data and no
    network access.
    """

    series_ids: list[str]
    known_names: list[str]
    k_mu: np.ndarray            # [K]
    k_sd: np.ndarray            # [K]
    s_mu: np.ndarray            # [R]
    s_sd: np.ndarray            # [R]
    static_raw: np.ndarray      # [S, R] unstandardised statics per series
    target_mu: np.ndarray       # [S]
    target_sd: np.ndarray       # [S]
    climatology: np.ndarray     # [S, 168]
    climatology_sd: np.ndarray  # [S, 168]
    target_mode: str = "zscore"
    cross_series: bool = False
    zone_labels: np.ndarray | None = None   # [S] zone id per series

    def offsets_for(self, times: np.ndarray) -> np.ndarray:
        """De-normalisation offset per (series, timestamp): ``[S, T]``.

        Must match the mode the model was trained under -- a mismatch here
        would silently shift every prediction.
        """
        if self.target_mode == "clim_residual":
            return self.climatology[:, _hour_of_week(times)].astype(np.float32)
        if self.target_mode == "zscore":
            return np.repeat(self.target_mu[:, None], len(times), axis=1).astype(np.float32)
        raise ValueError(f"Unknown target_mode: {self.target_mode!r}")

    @property
    def static_real(self) -> np.ndarray:
        """Standardised static covariates, ``[S, R]``."""
        return ((self.static_raw - self.s_mu) / self.s_sd).astype(np.float32)

    def series_index(self) -> dict[str, int]:
        """Map each series id to its integer index."""
        return {s: i for i, s in enumerate(self.series_ids)}

    def transform_known(
        self, frame: pd.DataFrame, prefix_raw: np.ndarray | None = None
    ) -> np.ndarray:
        """Featurise a covariate frame into a standardised ``[S, T, K]`` array.

        Applies the same steps as training: missingness masks, linear
        interpolation along time, hour-of-week climatology lookup, then
        standardisation with the stored statistics.

        Args:
            frame: covariate rows for the window to featurise.
            prefix_raw: optional ``[S, P, K]`` block of *raw* (un-imputed)
                covariates immediately preceding the window. Without it,
                missing values in the first hours have nothing earlier to
                interpolate from and fall back to edge values, which shifts
                roughly the first 24 steps away from what training saw.
        """
        frame = frame.sort_values([SERIES, TIME])
        series_ids = np.array(self.series_ids)
        times = np.sort(frame[TIME].unique())
        raw = _pivot(frame, series_ids, times, KNOWN_COLS)

        missing_idx = [KNOWN_COLS.index(c) for c in MISSING_COLS]
        masks = np.isnan(raw[:, :, missing_idx]).astype(np.float32)

        if prefix_raw is not None and len(prefix_raw):
            # Interpolate across the join, then keep only the requested window.
            offset = prefix_raw.shape[1]
            filled = _interpolate_gaps(
                np.concatenate([prefix_raw.astype(np.float32), raw], axis=1)
            )[:, offset:]
        else:
            filled = _interpolate_gaps(raw)

        how = _hour_of_week(times)
        clim = self.climatology[:, how][..., None]
        clim_sd = self.climatology_sd[:, how][..., None]

        blocks = [filled, masks, clim, clim_sd]
        if self.cross_series:
            # Recomputed here exactly as during training. Legitimate at
            # inference because every covariate is supplied for the whole
            # forecast window, so the aggregate uses nothing unavailable.
            strong_idx = [KNOWN_COLS.index(c) for c in CROSS_SERIES_COLS]
            system = filled[:, :, strong_idx].mean(axis=0, keepdims=True)
            blocks.append(np.repeat(system, filled.shape[0], axis=0))

            if self.zone_labels is None:
                raise ValueError(
                    "cross_series is set but zone_labels is missing; rebuild the "
                    "preprocessor from a panel (build_panel(..., cross_series=True))."
                )
            zone_mean = np.zeros_like(filled[:, :, strong_idx])
            for zone in np.unique(self.zone_labels):
                members = self.zone_labels == zone
                zone_mean[members] = filled[members][:, :, strong_idx].mean(
                    axis=0, keepdims=True
                )
            blocks.append(zone_mean)

        known = np.concatenate(blocks, axis=2)
        return ((known - self.k_mu) / self.k_sd).astype(np.float32)

    def state_dict(self) -> dict:
        """Serialise to plain python/numpy objects for ``torch.save``."""
        return {
            "series_ids": list(self.series_ids),
            "known_names": list(self.known_names),
            "k_mu": self.k_mu, "k_sd": self.k_sd,
            "s_mu": self.s_mu, "s_sd": self.s_sd,
            "static_raw": self.static_raw,
            "target_mu": self.target_mu, "target_sd": self.target_sd,
            "climatology": self.climatology, "climatology_sd": self.climatology_sd,
            "target_mode": self.target_mode,
            "cross_series": self.cross_series,
            "zone_labels": self.zone_labels,
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "Preprocessor":
        """Rebuild a preprocessor from :meth:`state_dict` output.

        Older checkpoints predate ``cross_series``/``zone_labels``; the flag is
        recovered from the feature names, and callers must supply zone labels
        (or rebuild the panel) if the aggregates need recomputing.
        """
        state = dict(state)
        state.setdefault("cross_series", cross_series_from_state(state))
        state.setdefault("zone_labels", None)
        return cls(**state)


@dataclass
class Panel:
    """Dense representation of the full covariate/target panel."""

    series_ids: np.ndarray          # [S] object
    times: np.ndarray               # [T] datetime64[ns]
    static_real: np.ndarray         # [S, R] float32, standardised
    static_cat: np.ndarray          # [S] int64, series index
    known: np.ndarray               # [S, T, K] float32, standardised
    target_raw: np.ndarray          # [S, T] float32, NaN where unknown
    target_norm: np.ndarray         # [S, T] float32, 0 where unknown
    target_known: np.ndarray        # [S, T] bool
    target_mu: np.ndarray           # [S] float32
    target_sd: np.ndarray           # [S] float32
    target_offset: np.ndarray       # [S, T] float32, per-step de-normalisation offset
    known_names: list[str]
    static_names: list[str]
    preprocessor: "Preprocessor | None" = None
    fit_steps: int = 0

    @property
    def n_series(self) -> int:
        """Number of series in the panel."""
        return len(self.series_ids)

    @property
    def n_steps(self) -> int:
        """Number of hourly timestamps in the panel."""
        return len(self.times)

    def denormalise(self, values: np.ndarray, series_idx: np.ndarray) -> np.ndarray:
        """Map normalised predictions back to raw target units."""
        mu = self.target_mu[series_idx][..., None]
        sd = self.target_sd[series_idx][..., None]
        return values * sd + mu


def _pivot(frame: pd.DataFrame, series_ids: np.ndarray, times: np.ndarray, cols: list[str]) -> np.ndarray:
    """Reshape a long frame into a dense ``[S, T, len(cols)]`` array."""
    time_pos = {t: i for i, t in enumerate(times)}
    series_pos = {s: i for i, s in enumerate(series_ids)}
    out = np.full((len(series_ids), len(times), len(cols)), np.nan, dtype=np.float32)
    si = frame[SERIES].map(series_pos).to_numpy()
    ti = frame[TIME].map(time_pos).to_numpy()
    out[si, ti] = frame[cols].to_numpy(dtype=np.float32)
    return out


def _interpolate_gaps(values: np.ndarray) -> np.ndarray:
    """Linearly interpolate NaNs along the time axis of a ``[S, T, K]`` array.

    Missingness here is scattered and completely at random, so linear
    interpolation along time recovers most of the signal; the accompanying
    binary masks let the model discount imputed points if it wants to.
    """
    out = values.copy()
    n_series, n_steps, n_feat = out.shape
    grid = np.arange(n_steps, dtype=np.float64)
    for s in range(n_series):
        for k in range(n_feat):
            column = out[s, :, k]
            bad = np.isnan(column)
            if not bad.any():
                continue
            good = ~bad
            if not good.any():
                column[:] = 0.0
                continue
            column[bad] = np.interp(grid[bad], grid[good], column[good])
    return out


def _hour_of_week(times: np.ndarray) -> np.ndarray:
    """Return the hour-of-week index (0..167) for each timestamp."""
    idx = pd.DatetimeIndex(times)
    return (idx.dayofweek * 24 + idx.hour).to_numpy()


def build_panel(
    history: pd.DataFrame,
    future: pd.DataFrame | None,
    *,
    fit_steps: int | None = None,
    target_mode: str = "zscore",
    cross_series: bool = False,
) -> Panel:
    """Assemble the dense panel from a labelled history and an unlabelled future.

    Args:
        history: rows containing covariates *and* ``target``.
        future: rows containing covariates only (the forecast window), or None.
        fit_steps: number of leading timesteps allowed to contribute to
            normalisation statistics and climatology. Defaults to the full
            history, and must be restricted when running an internal holdout
            so that no label information leaks backwards.
        target_mode: ``"zscore"`` normalises against a per-series mean;
            ``"clim_residual"`` normalises against the per-series hour-of-week
            climatology, so the network models deviations from the seasonal
            profile instead of the level itself.

    Returns:
        A :class:`Panel` covering ``history`` followed by ``future``.
    """
    history = history.sort_values([SERIES, TIME])
    frames = [history]
    if future is not None and len(future):
        future = future.sort_values([SERIES, TIME])
        frames.append(future)
    combined = pd.concat(frames, ignore_index=True, sort=False)

    series_ids = np.sort(history[SERIES].unique())
    times = np.sort(combined[TIME].unique())
    n_series, n_steps = len(series_ids), len(times)

    expected = n_series * n_steps
    if len(combined) != expected:
        raise ValueError(f"Panel is not rectangular: {len(combined)} rows, expected {expected}.")

    fit_steps = fit_steps if fit_steps is not None else history[TIME].nunique()

    # --- targets -------------------------------------------------------
    target_raw = _pivot(history, series_ids, times[: history[TIME].nunique()], [TARGET])[..., 0]
    if n_steps > target_raw.shape[1]:
        pad = np.full((n_series, n_steps - target_raw.shape[1]), np.nan, dtype=np.float32)
        target_raw = np.concatenate([target_raw, pad], axis=1)
    target_known = ~np.isnan(target_raw)

    fit_slice = target_raw[:, :fit_steps]
    target_mu = np.nanmean(fit_slice, axis=1).astype(np.float32)
    target_sd = np.nanstd(fit_slice, axis=1).astype(np.float32)
    target_sd = np.maximum(target_sd, 1e-3)

    # Per-series hour-of-week climatology, fitted strictly on the training
    # window. Used both as a decoder feature and (optionally) as the
    # de-normalisation offset.
    how = _hour_of_week(times)
    how_fit = how[:fit_steps]
    clim = np.zeros((n_series, 168), dtype=np.float32)
    clim_sd = np.zeros((n_series, 168), dtype=np.float32)
    for s in range(n_series):
        vals = target_raw[s, :fit_steps]
        ok = ~np.isnan(vals)
        for h in range(168):
            sel = ok & (how_fit == h)
            if sel.any():
                clim[s, h] = vals[sel].mean()
                clim_sd[s, h] = vals[sel].std()
            else:
                clim[s, h] = target_mu[s]

    if target_mode == "clim_residual":
        target_offset = clim[:, how].astype(np.float32)
    elif target_mode == "zscore":
        target_offset = np.repeat(target_mu[:, None], n_steps, axis=1)
    else:
        raise ValueError(f"Unknown target_mode: {target_mode!r}")

    target_norm = np.where(
        target_known, (target_raw - target_offset) / target_sd[:, None], 0.0
    ).astype(np.float32)

    # --- known covariates ----------------------------------------------
    raw_known = _pivot(combined, series_ids, times, KNOWN_COLS)
    missing_idx = [KNOWN_COLS.index(c) for c in MISSING_COLS]
    masks = np.isnan(raw_known[:, :, missing_idx]).astype(np.float32)
    filled = _interpolate_gaps(raw_known)

    # The climatology also enters as a decoder feature, so the model sees the
    # seasonal profile directly rather than having to rebuild it from calendar
    # terms. This turns the strongest classical baseline into a single input.
    clim_feat = clim[:, how][..., None]
    clim_sd_feat = clim_sd[:, how][..., None]

    extra_blocks = [filled, masks, clim_feat, clim_sd_feat]
    extra_names = (
        KNOWN_COLS
        + [f"{c}__isnan" for c in MISSING_COLS]
        + ["how_climatology", "how_climatology_sd"]
    )

    if cross_series:
        # Each series is otherwise modelled in isolation: nothing tells a unit
        # what the rest of the system is doing at the same hour. These
        # cross-sectional aggregates are legitimate at inference because every
        # covariate is known for the whole forecast window.
        strong_idx = [KNOWN_COLS.index(c) for c in CROSS_SERIES_COLS]
        system = filled[:, :, strong_idx].mean(axis=0, keepdims=True)  # [1, T, C]
        extra_blocks.append(np.repeat(system, n_series, axis=0))
        extra_names += [f"system_{c}" for c in CROSS_SERIES_COLS]

        # Same aggregate within each zone, since `zone_sin`/`zone_cos` imply the
        # units are grouped and a regional effect need not be system-wide.
        zone_key = static_frame_zone(history, series_ids)
        zone_mean = np.zeros_like(filled[:, :, strong_idx])
        for zone in np.unique(zone_key):
            members = zone_key == zone
            zone_mean[members] = filled[members][:, :, strong_idx].mean(axis=0, keepdims=True)
        extra_blocks.append(zone_mean)
        extra_names += [f"zone_{c}" for c in CROSS_SERIES_COLS]


    known = np.concatenate(extra_blocks, axis=2)
    known_names = extra_names

    # Standardise continuous known inputs on the fitting window only.
    fit_block = known[:, :fit_steps, :]
    k_mu = fit_block.mean(axis=(0, 1))
    k_sd = np.maximum(fit_block.std(axis=(0, 1)), 1e-6)
    known = ((known - k_mu) / k_sd).astype(np.float32)

    # --- statics --------------------------------------------------------
    static_frame = history.groupby(SERIES)[STATIC_COLS].first().reindex(series_ids)
    static_raw = static_frame.to_numpy(dtype=np.float32)
    s_mu, s_sd = static_raw.mean(axis=0), np.maximum(static_raw.std(axis=0), 1e-6)
    static_real = ((static_raw - s_mu) / s_sd).astype(np.float32)

    preprocessor = Preprocessor(
        series_ids=[str(s) for s in series_ids],
        known_names=known_names,
        k_mu=k_mu.astype(np.float32),
        k_sd=k_sd.astype(np.float32),
        s_mu=s_mu.astype(np.float32),
        s_sd=s_sd.astype(np.float32),
        static_raw=static_raw,
        target_mu=target_mu,
        target_sd=target_sd,
        climatology=clim,
        climatology_sd=clim_sd,
        target_mode=target_mode,
        cross_series=cross_series,
        zone_labels=static_frame_zone(history, series_ids) if cross_series else None,
    )

    return Panel(
        series_ids=series_ids,
        times=times,
        static_real=static_real,
        static_cat=np.arange(n_series, dtype=np.int64),
        known=known,
        target_raw=target_raw,
        target_norm=target_norm,
        target_known=target_known,
        target_mu=target_mu,
        target_sd=target_sd,
        target_offset=target_offset,
        known_names=known_names,
        static_names=STATIC_COLS,
        preprocessor=preprocessor,
        fit_steps=fit_steps,
    )


def load_frames(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, validation covariates and the validation forecast index."""
    train = pd.read_csv(data_dir / "train.csv", parse_dates=[TIME])
    val_input = pd.read_csv(data_dir / "validation_input.csv", parse_dates=[TIME])
    val_index = pd.read_csv(data_dir / "forecast_index_validation.csv", parse_dates=[TIME])
    return train, val_input, val_index
