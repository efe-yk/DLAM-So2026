"""Sequence-to-sequence Bi-LSTM forecaster.

Serves two purposes:

1. **Baseline** -- the exposé commits to an LSTM comparison, and it isolates
   how much of the TFT's accuracy comes from variable selection and attention
   rather than from recurrence over the same inputs.
2. **Ensemble member** -- seed ensembling of TFTs capped out at +3% because
   member errors correlate at ~0.89. A structurally different model should
   decorrelate further, which is where the remaining gain lives.

Deliberately kept simple: a bidirectional encoder over the history window, a
unidirectional decoder over the known-future covariates, conditioned on a
static embedding. No variable selection, no attention -- that is the point of
the comparison.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass
class LSTMConfig:
    """Hyperparameters for :class:`LSTMForecaster`."""

    n_known: int
    n_observed: int
    n_static_real: int
    n_series: int
    encoder_len: int = 336
    decoder_len: int = 336
    d_model: int = 128
    layers: int = 2
    dropout: float = 0.1
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)
    bidirectional: bool = True

    @property
    def n_quantiles(self) -> int:
        """Number of predicted quantile levels."""
        return len(self.quantiles)


class LSTMForecaster(nn.Module):
    """Encoder/decoder LSTM producing direct multi-horizon quantile forecasts."""

    def __init__(self, cfg: LSTMConfig) -> None:
        """Build the encoder, decoder and projection heads."""
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        directions = 2 if cfg.bidirectional else 1

        self.series_embedding = nn.Embedding(cfg.n_series, d)
        self.static_proj = nn.Sequential(
            nn.Linear(cfg.n_static_real + d, d), nn.ELU(), nn.Linear(d, d)
        )

        self.encoder_in = nn.Linear(cfg.n_known + cfg.n_observed, d)
        self.decoder_in = nn.Linear(cfg.n_known, d)

        self.encoder = nn.LSTM(
            d, d, cfg.layers, batch_first=True, bidirectional=cfg.bidirectional,
            dropout=cfg.dropout if cfg.layers > 1 else 0.0,
        )
        # Encoder state is folded to the decoder's width so a bidirectional
        # encoder can still initialise a unidirectional decoder.
        self.bridge_h = nn.Linear(d * directions, d)
        self.bridge_c = nn.Linear(d * directions, d)

        self.decoder = nn.LSTM(
            d, d, cfg.layers, batch_first=True,
            dropout=cfg.dropout if cfg.layers > 1 else 0.0,
        )

        self.head = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(d * 2, d),  # decoder output concatenated with static context
            nn.ELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, cfg.n_quantiles),
        )

    def forward(
        self,
        known: Tensor,
        observed: Tensor,
        static_real: Tensor,
        series_idx: Tensor,
        need_weights: bool = False,
    ) -> dict[str, Tensor]:
        """Predict decoder-window quantiles.

        Args:
            known: ``[B, encoder_len + decoder_len, n_known]``.
            observed: ``[B, encoder_len, n_observed]`` past-only inputs.
            static_real: ``[B, n_static_real]``.
            series_idx: ``[B]`` integer series identifiers.
            need_weights: accepted for interface parity with the TFT; this
                model exposes no attention weights.

        Returns:
            Dict with ``prediction`` of shape ``[B, decoder_len, n_quantiles]``.
        """
        enc_len = self.cfg.encoder_len
        batch = known.shape[0]

        static = self.static_proj(
            torch.cat([self.series_embedding(series_idx), static_real], dim=-1)
        )

        enc_input = self.encoder_in(torch.cat([known[:, :enc_len], observed], dim=-1))
        enc_out, (h_n, c_n) = self.encoder(enc_input)

        # Merge direction/layer state into the decoder's initial state.
        layers = self.cfg.layers
        directions = 2 if self.cfg.bidirectional else 1
        h_n = h_n.view(layers, directions, batch, self.cfg.d_model)
        c_n = c_n.view(layers, directions, batch, self.cfg.d_model)
        h_n = h_n.permute(0, 2, 1, 3).reshape(layers, batch, -1)
        c_n = c_n.permute(0, 2, 1, 3).reshape(layers, batch, -1)
        h0 = torch.tanh(self.bridge_h(h_n)).contiguous()
        c0 = torch.tanh(self.bridge_c(c_n)).contiguous()

        dec_input = self.decoder_in(known[:, enc_len:])
        dec_out, _ = self.decoder(dec_input, (h0, c0))

        context = static.unsqueeze(1).expand(-1, dec_out.shape[1], -1)
        prediction = self.head(torch.cat([dec_out, context], dim=-1))
        return {"prediction": prediction}
