"""A from-scratch Temporal Fusion Transformer.

Implements the architecture of Lim et al., *Temporal Fusion Transformers for
Interpretable Multi-horizon Time Series Forecasting* (IJF 2021):

    static covariate encoders -> variable selection networks -> LSTM
    encoder/decoder -> static enrichment -> interpretable multi-head
    attention -> position-wise feed-forward -> quantile heads

Everything is plain ``torch.nn`` so the final submission needs only torch,
numpy and pandas at inference time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class ScalarEmbedding(nn.Module):
    """Embed ``V`` scalar variables, each with its own affine map.

    Equivalent to a list of ``V`` separate ``nn.Linear(1, d_model)`` layers,
    but expressed as one broadcast multiply so the whole set costs a single
    kernel instead of ``V`` tiny matmuls.
    """

    def __init__(self, n_vars: int, d_model: int) -> None:
        """Create per-variable scale and offset parameters."""
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_vars, d_model))
        self.bias = nn.Parameter(torch.zeros(n_vars, d_model))
        nn.init.uniform_(self.weight, -1.0, 1.0)

    def forward(self, x: Tensor) -> Tensor:
        """Map ``[..., V]`` to ``[..., V, d_model]``."""
        return x.unsqueeze(-1) * self.weight + self.bias


class GroupedLinear(nn.Module):
    """An independent linear map per group, batched into one einsum.

    Maps ``[..., G, d_in]`` to ``[..., G, d_out]`` where every group ``g``
    owns its own weight matrix. Used to run a variable selection network's
    per-variable GRNs in parallel.
    """

    def __init__(self, n_groups: int, d_in: int, d_out: int, bias: bool = True) -> None:
        """Initialise per-group weights the way ``nn.Linear`` would."""
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_groups, d_in, d_out))
        self.bias = nn.Parameter(torch.zeros(n_groups, d_out)) if bias else None
        bound = 1.0 / math.sqrt(d_in)
        nn.init.uniform_(self.weight, -bound, bound)
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        """Apply each group's linear map to its own slice."""
        out = torch.einsum("...gi,gio->...go", x, self.weight)
        return out if self.bias is None else out + self.bias


class GroupedGRN(nn.Module):
    """A :class:`GatedResidualNetwork` replicated independently per group."""

    def __init__(self, n_groups: int, d_model: int, dropout: float = 0.1) -> None:
        """Build grouped projections mirroring the scalar GRN."""
        super().__init__()
        self.fc1 = GroupedLinear(n_groups, d_model, d_model)
        self.fc2 = GroupedLinear(n_groups, d_model, d_model)
        self.gate = GroupedLinear(n_groups, d_model, d_model * 2)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
        self.elu = nn.ELU()

    def forward(self, x: Tensor) -> Tensor:
        """Run every group's gated residual transform at once."""
        hidden = self.fc2(self.elu(self.fc1(x)))
        value, gate = self.gate(self.dropout(hidden)).chunk(2, dim=-1)
        return self.norm(value * torch.sigmoid(gate) + x)


class GatedLinearUnit(nn.Module):
    """GLU: elementwise gate over a linear projection."""

    def __init__(self, d_in: int, d_out: int, dropout: float = 0.0) -> None:
        """Build the value and gate projections."""
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_in, d_out * 2)
        self.d_out = d_out

    def forward(self, x: Tensor) -> Tensor:
        """Apply dropout, project, and gate."""
        value, gate = self.fc(self.dropout(x)).chunk(2, dim=-1)
        return value * torch.sigmoid(gate)


class AddNorm(nn.Module):
    """Residual add followed by layer normalisation."""

    def __init__(self, d_model: int) -> None:
        """Create the normalisation layer."""
        super().__init__()
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        """Add the skip connection and normalise."""
        return self.norm(x + skip)


class GatedResidualNetwork(nn.Module):
    """The GRN building block used throughout the TFT.

    Optionally conditions on a static context vector, and projects the skip
    connection when the input and output widths differ.
    """

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        dropout: float = 0.1,
        d_context: int | None = None,
    ) -> None:
        """Build the two-layer conditioned residual block."""
        super().__init__()
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.context = nn.Linear(d_context, d_hidden, bias=False) if d_context else None
        self.elu = nn.ELU()
        self.fc2 = nn.Linear(d_hidden, d_hidden)
        self.glu = GatedLinearUnit(d_hidden, d_out, dropout)
        self.add_norm = AddNorm(d_out)

    def forward(self, x: Tensor, context: Tensor | None = None) -> Tensor:
        """Run the gated residual transform, optionally with static context."""
        hidden = self.fc1(x)
        if self.context is not None and context is not None:
            hidden = hidden + self.context(context)
        hidden = self.fc2(self.elu(hidden))
        return self.add_norm(self.glu(hidden), self.skip(x))


class VariableSelectionNetwork(nn.Module):
    """Instance-wise soft feature selection over a set of scalar inputs.

    Each of the ``n_vars`` inputs is projected to ``d_model`` by its own GRN;
    a softmax over the flattened inputs (optionally conditioned on static
    context) produces per-sample selection weights used to combine them.
    The weights are returned for interpretability analysis.
    """

    def __init__(
        self,
        n_vars: int,
        d_model: int,
        dropout: float = 0.1,
        d_context: int | None = None,
    ) -> None:
        """Build per-variable GRNs and the selection-weight GRN."""
        super().__init__()
        self.n_vars = n_vars
        self.flat_grn = GatedResidualNetwork(
            n_vars * d_model, d_model, n_vars, dropout, d_context
        )
        self.var_grns = GroupedGRN(n_vars, d_model, dropout)

    def forward(self, embeddings: Tensor, context: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Combine variable embeddings into one vector per position.

        Args:
            embeddings: ``[..., n_vars, d_model]`` per-variable embeddings.
            context: optional ``[..., d_context]`` static context.

        Returns:
            The selected representation ``[..., d_model]`` and the selection
            weights ``[..., n_vars]``.
        """
        flat = embeddings.flatten(start_dim=-2)
        weights = torch.softmax(self.flat_grn(flat, context), dim=-1)
        processed = self.var_grns(embeddings)
        combined = (processed * weights.unsqueeze(-1)).sum(dim=-2)
        return combined, weights


class InterpretableMultiHeadAttention(nn.Module):
    """Multi-head attention with a single shared value projection.

    Sharing values across heads and averaging the head outputs (rather than
    concatenating) lets the attention weights be read as a single
    interpretable distribution over time, as described in the TFT paper.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        """Build the per-head query/key projections and shared value projection."""
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads.")
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, self.d_head)
        self.attn_dropout = nn.Dropout(dropout)
        self.out = nn.Linear(self.d_head, d_model)
        self.out_dropout = nn.Dropout(dropout)

    def forward(
        self, q: Tensor, k: Tensor, v: Tensor, mask: Tensor, need_weights: bool = False
    ) -> tuple[Tensor, Tensor | None]:
        """Attend from ``q`` over ``k``/``v`` under a boolean ``mask``.

        Args:
            q: ``[B, Lq, D]`` queries.
            k: ``[B, Lk, D]`` keys.
            v: ``[B, Lk, D]`` values.
            mask: ``[Lq, Lk]`` boolean, True where attention is *disallowed*.
            need_weights: return the attention distribution. This forces the
                explicit softmax path; when False a fused kernel is used,
                which avoids materialising the ``[B, H, Lq, Lk]`` score
                matrix and is markedly faster for long windows.

        Returns:
            Attended output ``[B, Lq, D]`` and, if requested, head-averaged
            attention weights ``[B, Lq, Lk]``.
        """
        batch, len_q, _ = q.shape
        len_k = k.shape[1]
        qh = self.q(q).view(batch, len_q, self.n_heads, self.d_head).transpose(1, 2)
        kh = self.k(k).view(batch, len_k, self.n_heads, self.d_head).transpose(1, 2)
        vh = self.v(v).unsqueeze(1)  # shared across heads: [B, 1, Lk, d_head]

        if need_weights:
            scores = qh @ kh.transpose(-2, -1) / self.d_head**0.5
            scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
            weights = self.attn_dropout(torch.softmax(scores, dim=-1))
            merged = (weights @ vh).mean(dim=1)
            return self.out_dropout(self.out(merged)), weights.mean(dim=1)

        head_out = F.scaled_dot_product_attention(
            qh,
            kh,
            vh.expand(-1, self.n_heads, -1, -1),
            attn_mask=(~mask).unsqueeze(0).unsqueeze(0),
            dropout_p=self.attn_dropout.p if self.training else 0.0,
        )
        return self.out_dropout(self.out(head_out.mean(dim=1))), None


@dataclass
class TFTConfig:
    """Hyperparameters for :class:`TemporalFusionTransformer`."""

    n_known: int
    n_observed: int
    n_static_real: int
    n_series: int
    encoder_len: int = 336
    decoder_len: int = 336
    d_model: int = 128
    n_heads: int = 4
    dropout: float = 0.1
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)
    series_embed_dim: int = 32
    lstm_layers: int = 1

    @property
    def n_quantiles(self) -> int:
        """Number of predicted quantile levels."""
        return len(self.quantiles)


class TemporalFusionTransformer(nn.Module):
    """Temporal Fusion Transformer for direct multi-horizon forecasting."""

    def __init__(self, cfg: TFTConfig) -> None:
        """Assemble every TFT submodule from the config."""
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        drop = cfg.dropout

        # --- input embeddings: one linear per scalar variable -------------
        self.series_embedding = nn.Embedding(cfg.n_series, d)
        self.static_real_proj = ScalarEmbedding(cfg.n_static_real, d)
        self.known_proj = ScalarEmbedding(cfg.n_known, d)
        self.observed_proj = ScalarEmbedding(cfg.n_observed, d)

        n_static_vars = cfg.n_static_real + 1  # + series embedding
        self.static_vsn = VariableSelectionNetwork(n_static_vars, d, drop)

        # --- static context vectors --------------------------------------
        self.ctx_selection = GatedResidualNetwork(d, d, d, drop)
        self.ctx_enrichment = GatedResidualNetwork(d, d, d, drop)
        self.ctx_hidden = GatedResidualNetwork(d, d, d, drop)
        self.ctx_cell = GatedResidualNetwork(d, d, d, drop)

        # --- temporal variable selection ---------------------------------
        self.encoder_vsn = VariableSelectionNetwork(
            cfg.n_known + cfg.n_observed, d, drop, d_context=d
        )
        self.decoder_vsn = VariableSelectionNetwork(cfg.n_known, d, drop, d_context=d)

        # --- locality enhancement: seq2seq LSTM ---------------------------
        self.encoder_lstm = nn.LSTM(d, d, cfg.lstm_layers, batch_first=True,
                                    dropout=drop if cfg.lstm_layers > 1 else 0.0)
        self.decoder_lstm = nn.LSTM(d, d, cfg.lstm_layers, batch_first=True,
                                    dropout=drop if cfg.lstm_layers > 1 else 0.0)
        self.lstm_gate = GatedLinearUnit(d, d, drop)
        self.lstm_norm = AddNorm(d)

        # --- static enrichment + attention --------------------------------
        self.enrichment = GatedResidualNetwork(d, d, d, drop, d_context=d)
        self.attention = InterpretableMultiHeadAttention(d, cfg.n_heads, drop)
        self.attn_gate = GatedLinearUnit(d, d, drop)
        self.attn_norm = AddNorm(d)

        self.position_wise = GatedResidualNetwork(d, d, d, drop)
        self.final_gate = GatedLinearUnit(d, d, drop)
        self.final_norm = AddNorm(d)
        self.output = nn.Linear(d, cfg.n_quantiles)

        self.register_buffer("attn_mask", self._build_mask(), persistent=False)

    def _build_mask(self) -> Tensor:
        """Mask so each decoder step sees all history and only its own past."""
        enc, dec = self.cfg.encoder_len, self.cfg.decoder_len
        mask = torch.zeros(dec, enc + dec, dtype=torch.bool)
        causal = torch.ones(dec, dec, dtype=torch.bool).triu(diagonal=1)
        mask[:, enc:] = causal
        return mask

    def forward(
        self,
        known: Tensor,
        observed: Tensor,
        static_real: Tensor,
        series_idx: Tensor,
        need_weights: bool = False,
    ) -> dict[str, Tensor]:
        """Predict quantiles for the decoder window.

        Args:
            known: ``[B, encoder_len + decoder_len, n_known]``.
            observed: ``[B, encoder_len, n_observed]`` past-only inputs.
            static_real: ``[B, n_static_real]``.
            series_idx: ``[B]`` integer series identifiers.

        Returns:
            Dict with ``prediction`` ``[B, decoder_len, n_quantiles]`` plus
            attention and variable-selection weights for interpretation.
        """
        enc_len = self.cfg.encoder_len

        # Static pathway.
        static_emb = torch.cat(
            [
                self.series_embedding(series_idx).unsqueeze(-2),
                self.static_real_proj(static_real),
            ],
            dim=-2,
        )
        static_vec, static_weights = self.static_vsn(static_emb)
        c_sel = self.ctx_selection(static_vec)
        c_enr = self.ctx_enrichment(static_vec)
        c_hid = self.ctx_hidden(static_vec)
        c_cel = self.ctx_cell(static_vec)

        # Temporal variable selection.
        enc_vars = torch.cat(
            [self.known_proj(known[:, :enc_len]), self.observed_proj(observed)], dim=-2
        )
        dec_vars = self.known_proj(known[:, enc_len:])
        enc_input, enc_weights = self.encoder_vsn(enc_vars, c_sel.unsqueeze(1))
        dec_input, dec_weights = self.decoder_vsn(dec_vars, c_sel.unsqueeze(1))

        # Seq2seq locality enhancement, initialised from static context.
        layers = self.cfg.lstm_layers
        h0 = c_hid.unsqueeze(0).expand(layers, -1, -1).contiguous()
        c0 = c_cel.unsqueeze(0).expand(layers, -1, -1).contiguous()
        enc_out, state = self.encoder_lstm(enc_input, (h0, c0))
        dec_out, _ = self.decoder_lstm(dec_input, state)

        lstm_out = torch.cat([enc_out, dec_out], dim=1)
        vsn_out = torch.cat([enc_input, dec_input], dim=1)
        temporal = self.lstm_norm(self.lstm_gate(lstm_out), vsn_out)

        # Static enrichment then interpretable attention over the full window.
        enriched = self.enrichment(temporal, c_enr.unsqueeze(1))
        queries = enriched[:, enc_len:]
        attended, attn_weights = self.attention(
            queries, enriched, enriched, self.attn_mask, need_weights
        )
        attended = self.attn_norm(self.attn_gate(attended), queries)

        out = self.position_wise(attended)
        out = self.final_norm(self.final_gate(out), temporal[:, enc_len:])
        return {
            "prediction": self.output(out),
            "attention": attn_weights,
            "static_weights": static_weights,
            "encoder_weights": enc_weights,
            "decoder_weights": dec_weights,
        }


class QuantileLoss(nn.Module):
    """Pinball loss over several quantiles, evaluated in raw target units.

    WAPE is a ratio of summed absolute errors on the original scale, so the
    loss is deliberately *not* computed in normalised space: predictions are
    de-normalised first, which makes the q=0.5 pinball term proportional to
    the quantity the leaderboard actually measures.
    """

    def __init__(self, quantiles: tuple[float, ...]) -> None:
        """Store the quantile levels."""
        super().__init__()
        self.register_buffer("quantiles", torch.tensor(quantiles), persistent=False)

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        """Average pinball loss over quantiles, horizon and batch.

        Args:
            prediction: ``[B, H, Q]`` de-normalised quantile forecasts.
            target: ``[B, H]`` de-normalised actuals.
        """
        errors = target.unsqueeze(-1) - prediction
        q = self.quantiles.view(1, 1, -1)
        return torch.max(q * errors, (q - 1) * errors).sum(dim=-1).mean()
