"""Shared design matrix for the gradient-boosting component.

Training and inference must build byte-identical features. Keeping that logic
in one place is deliberate: three separate bugs in this project came from a
model being trained one way and fed data prepared another way, and a silent
feature mismatch here would degrade the blend without raising anything.
"""

from __future__ import annotations

import numpy as np

# Covariates whose local trajectory is summarised by centred rolling means.
# The trees see one timestep at a time, so without these they cannot tell a
# rising queue from a falling one. Distinct from `CROSS_SERIES_COLS`, which
# selects what gets aggregated *across* series.
WINDOW_COLS = (
    "queue_pressure_forecast",
    "network_pressure_forecast",
    "workload_intensity",
    "shock_risk",
    "event_load_forecast",
    "demand_forecast",
)


def centred_rolling(series: np.ndarray, width: int) -> np.ndarray:
    """Centred moving average along axis 0, edge-padded.

    Legitimate for this task because every covariate is known for the whole
    forecast window, so a window spanning ``t±k`` uses no unavailable value.

    Args:
        series: ``[T, C]`` values for one series.
        width: window width in hours.

    Returns:
        ``[T, C]`` smoothed values.
    """
    kernel = np.ones(width, dtype=np.float32) / width
    pad = width // 2
    return np.stack(
        [
            np.convolve(np.pad(series[:, j], pad, mode="edge"), kernel, mode="same")[
                pad : pad + len(series)
            ]
            for j in range(series.shape[1])
        ],
        axis=1,
    )


def design_matrix(
    known: np.ndarray,
    index: np.ndarray,
    known_names: list[str],
    cov_windows: tuple[int, ...] | list[int],
) -> np.ndarray:
    """Build the GBM design matrix from a dense covariate panel.

    Column order is fixed and must not change: ``[known features, series id,
    <rolling means, one block per window width>]``. The series id sits at
    ``known.shape[2]``, which is the index registered as categorical when the
    model was fitted.

    Args:
        known: ``[S, T, K]`` standardised covariates for the full span, so the
            rolling means see real context rather than padding at the edges.
        index: timesteps to emit rows for, as offsets into ``T``.
        known_names: feature names matching ``known``'s last axis.
        cov_windows: rolling-mean widths in hours.

    Returns:
        ``[S * len(index), K + 1 + len(cov_windows) * len(WINDOW_COLS)]``,
        series-major to match the panel's own ordering.
    """
    n_series = known.shape[0]
    strong = [known_names.index(c) for c in WINDOW_COLS if c in known_names]
    rows = []
    for s in range(n_series):
        columns = [
            known[s, index],
            np.full((len(index), 1), s, dtype=np.float32),
        ]
        for width in cov_windows:
            columns.append(centred_rolling(known[s][:, strong], width)[index])
        rows.append(np.concatenate(columns, axis=1))
    return np.concatenate(rows)


def n_features(n_known: int, cov_windows: tuple[int, ...] | list[int]) -> int:
    """Expected column count, for validating a loaded model."""
    return n_known + 1 + len(cov_windows) * len(WINDOW_COLS)
