"""Model factory shared by training, evaluation and inference.

Every script loads checkpoints through :func:`model_from_blob`, so adding an
architecture only requires registering it here rather than editing each entry
point. Checkpoints record their own ``arch``, and older ones without the field
are treated as TFTs.
"""

from __future__ import annotations

from dataclasses import asdict

from torch import nn

from .lstm import LSTMConfig, LSTMForecaster
from .tft import TFTConfig, TemporalFusionTransformer

ARCHITECTURES = ("tft", "lstm")


def build_model(
    arch: str,
    *,
    n_known: int,
    n_observed: int,
    n_static_real: int,
    n_series: int,
    encoder_len: int,
    decoder_len: int,
    d_model: int,
    dropout: float,
    quantiles: tuple[float, ...],
    n_heads: int = 4,
    lstm_layers: int = 1,
) -> nn.Module:
    """Instantiate a forecaster by name.

    Shared arguments are spelled out so both architectures are configured from
    one call site; architecture-specific options fall back to sane defaults.
    """
    common = dict(
        n_known=n_known,
        n_observed=n_observed,
        n_static_real=n_static_real,
        n_series=n_series,
        encoder_len=encoder_len,
        decoder_len=decoder_len,
        d_model=d_model,
        dropout=dropout,
        quantiles=quantiles,
    )
    if arch == "tft":
        return TemporalFusionTransformer(
            TFTConfig(**common, n_heads=n_heads, lstm_layers=lstm_layers)
        )
    if arch == "lstm":
        return LSTMForecaster(LSTMConfig(**common, layers=max(2, lstm_layers)))
    raise ValueError(f"Unknown architecture {arch!r}; expected one of {ARCHITECTURES}.")


def arch_of(model: nn.Module) -> str:
    """Return the registry name for a model instance."""
    if isinstance(model, TemporalFusionTransformer):
        return "tft"
    if isinstance(model, LSTMForecaster):
        return "lstm"
    raise ValueError(f"Unregistered model type {type(model).__name__}.")


def config_of(model: nn.Module) -> dict:
    """Serialise a model's config dataclass for checkpointing."""
    return asdict(model.cfg)


def model_from_blob(blob: dict) -> nn.Module:
    """Rebuild a model from a saved checkpoint dictionary."""
    arch = blob.get("arch", "tft")
    cfg_dict = dict(blob["tft_config"])  # historical key, used for both architectures
    cfg_dict["quantiles"] = tuple(cfg_dict["quantiles"])
    if arch == "tft":
        model = TemporalFusionTransformer(TFTConfig(**cfg_dict))
    elif arch == "lstm":
        model = LSTMForecaster(LSTMConfig(**cfg_dict))
    else:
        raise ValueError(f"Unknown architecture {arch!r} in checkpoint.")
    model.load_state_dict(blob["state_dict"])
    return model
