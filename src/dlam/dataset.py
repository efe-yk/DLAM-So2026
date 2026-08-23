"""Window sampling over the dense panel.

The private test window sits 336 hours after the last *labelled* timestep,
because validation labels are never released. Validation, by contrast, starts
immediately after the labelled history. A single checkpoint has to serve both.

Rather than shifting the encoder around, the encoder always sits directly
before the decoder and the target channel carries an explicit availability
mask: the trailing ``gap`` steps of the encoder have their target blanked out
and flagged. Training samples a gap from ``{0, 336}``, so the model learns to
forecast both with fresh history and across a two-week label blackout, while
still consuming every known covariate in the encoder window.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .data import Panel


class WindowDataset(Dataset):
    """Fixed-length encoder/decoder windows drawn from a :class:`Panel`."""

    def __init__(
        self,
        panel: Panel,
        encoder_len: int,
        decoder_len: int,
        decoder_starts: np.ndarray,
        gaps: tuple[int, ...] = (0,),
        rng_seed: int = 0,
        require_targets: bool = True,
    ) -> None:
        """Index all valid (series, window start) pairs.

        Args:
            panel: source panel.
            encoder_len: history length fed to the encoder.
            decoder_len: forecast horizon produced in one shot.
            decoder_starts: candidate decoder start indices into the panel.
            gaps: label-blackout lengths to sample from, in hours.
            rng_seed: seed for gap sampling.
            require_targets: drop windows whose decoder targets are unknown
                (set False for inference windows).
        """
        self.panel = panel
        self.encoder_len = encoder_len
        self.decoder_len = decoder_len
        self.gaps = gaps
        self.require_targets = require_targets
        self.rng = np.random.default_rng(rng_seed)

        starts = np.asarray(decoder_starts, dtype=np.int64)
        starts = starts[(starts - encoder_len >= 0) & (starts + decoder_len <= panel.n_steps)]
        self.index = np.array(
            [(s, t) for s in range(panel.n_series) for t in starts], dtype=np.int64
        )
        if require_targets:
            keep = [
                i
                for i, (s, t) in enumerate(self.index)
                if panel.target_known[s, t : t + decoder_len].all()
            ]
            self.index = self.index[keep]

    def __len__(self) -> int:
        """Number of windows."""
        return len(self.index)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        """Materialise one encoder/decoder window."""
        series_idx, dec_start = self.index[i]
        enc_start = dec_start - self.encoder_len
        dec_end = dec_start + self.decoder_len
        panel = self.panel

        known = panel.known[series_idx, enc_start:dec_end]

        target_norm = panel.target_norm[series_idx, enc_start:dec_start].copy()
        available = panel.target_known[series_idx, enc_start:dec_start].astype(np.float32)

        gap = int(self.gaps[self.rng.integers(len(self.gaps))]) if len(self.gaps) > 1 else self.gaps[0]
        if gap > 0:
            target_norm[-gap:] = 0.0
            available[-gap:] = 0.0
        target_norm = target_norm * available

        observed = np.stack([target_norm, available], axis=-1)

        target = panel.target_raw[series_idx, dec_start:dec_end]
        target = np.nan_to_num(target, nan=0.0)

        # Per-step offset for the decoder window: a constant series mean under
        # `zscore`, or the hour-of-week climatology under `clim_residual`.
        offset = panel.target_offset[series_idx, dec_start:dec_end]

        return {
            "known": torch.from_numpy(np.ascontiguousarray(known)),
            "observed": torch.from_numpy(observed),
            "static_real": torch.from_numpy(panel.static_real[series_idx]),
            "series_idx": torch.tensor(series_idx, dtype=torch.long),
            "target": torch.from_numpy(target.astype(np.float32)),
            "target_offset": torch.from_numpy(np.ascontiguousarray(offset)),
            "target_mu": torch.tensor(panel.target_mu[series_idx]),
            "target_sd": torch.tensor(panel.target_sd[series_idx]),
            "dec_start": torch.tensor(dec_start, dtype=torch.long),
        }


def make_training_starts(
    n_steps: int,
    encoder_len: int,
    decoder_len: int,
    stride: int = 1,
    max_start: int | None = None,
) -> np.ndarray:
    """Enumerate decoder start indices for training windows."""
    last = (max_start if max_start is not None else n_steps) - decoder_len
    return np.arange(encoder_len, last + 1, stride, dtype=np.int64)
