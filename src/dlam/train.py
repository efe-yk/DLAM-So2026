"""Training and evaluation loop for the TFT forecaster."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import Panel
from .dataset import WindowDataset
from .metrics import all_metrics
from .models import build_model as _build
from .tft import QuantileLoss


@dataclass
class TrainConfig:
    """Optimisation and windowing settings."""

    encoder_len: int = 504
    decoder_len: int = 336
    d_model: int = 128
    n_heads: int = 4
    dropout: float = 0.1
    lstm_layers: int = 1
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)
    train_gaps: tuple[int, ...] = (0, 336)
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-2
    epochs: int = 20
    stride: int = 8
    grad_clip: float = 1.0
    warmup_frac: float = 0.05
    arch: str = "tft"
    seed: int = 1234
    num_workers: int = 0
    amp: bool = False
    save_epochs: bool = False
    """Keep a checkpoint per epoch, enabling snapshot ensembles for free."""


def pick_device() -> torch.device:
    """Return the best available torch device."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch RNGs."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(panel: Panel, cfg: TrainConfig):
    """Instantiate the configured architecture, sized for a given panel."""
    return _build(
        cfg.arch,
        n_known=panel.known.shape[2],
        n_observed=2,  # normalised target + availability mask
        n_static_real=panel.static_real.shape[1],
        n_series=panel.n_series,
        encoder_len=cfg.encoder_len,
        decoder_len=cfg.decoder_len,
        d_model=cfg.d_model,
        dropout=cfg.dropout,
        quantiles=cfg.quantiles,
        n_heads=cfg.n_heads,
        lstm_layers=cfg.lstm_layers,
    )


def _to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    """Move a collated batch onto the target device."""
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def forward_batch(
    model,
    batch: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the model and de-normalise its quantile predictions.

    Returns:
        De-normalised quantile predictions ``[B, H, Q]`` and the median
        forecast ``[B, H]`` used as the point prediction.
    """
    out = model(batch["known"], batch["observed"], batch["static_real"], batch["series_idx"])
    sd = batch["target_sd"].view(-1, 1, 1)
    offset = batch["target_offset"].unsqueeze(-1)  # [B, H, 1]
    pred = out["prediction"] * sd + offset
    median_idx = model.cfg.quantiles.index(0.5)
    return pred, pred[..., median_idx]


@torch.no_grad()
def evaluate(
    model,
    loader: DataLoader,
    device: torch.device,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Score the model over a loader and return metrics plus raw arrays."""
    model.eval()
    preds, actuals = [], []
    for batch in loader:
        batch = _to_device(batch, device)
        _, median = forward_batch(model, batch)
        preds.append(median.float().cpu().numpy())
        actuals.append(batch["target"].float().cpu().numpy())
    pred = np.concatenate(preds)
    actual = np.concatenate(actuals)
    return all_metrics(actual, pred), pred, actual


def train(
    panel: Panel,
    train_ds: WindowDataset,
    eval_loaders: dict[str, DataLoader],
    cfg: TrainConfig,
    out_dir: Path,
    log_every: int = 50,
) -> tuple[torch.nn.Module, dict]:
    """Train the TFT, checkpointing whenever holdout WAPE improves.

    Args:
        panel: panel the windows were drawn from.
        train_ds: training window dataset.
        eval_loaders: named loaders to score after each epoch. The loader named
            ``"val"`` drives model selection.
        cfg: optimisation settings.
        out_dir: directory for ``best.pt`` and ``history.json``.

    Returns:
        The model with best-holdout weights restored, and the training history.
    """
    set_seed(cfg.seed)
    device = pick_device()
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(panel, cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device}  parameters={n_params:,}")

    loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        drop_last=True,
        pin_memory=(device.type == "cuda"),
    )
    criterion = QuantileLoss(cfg.quantiles).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    total_steps = len(loader) * cfg.epochs
    warmup = max(1, int(total_steps * cfg.warmup_frac))

    def lr_at(step: int) -> float:
        """Linear warmup then cosine decay to 3% of peak."""
        if step < warmup:
            return step / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lr_at)

    history: dict = {"config": asdict(cfg), "epochs": [], "n_params": n_params}
    best_wape = float("inf")
    step = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        started = time.time()
        running = 0.0
        for i, batch in enumerate(loader, 1):
            batch = _to_device(batch, device)
            pred, _ = forward_batch(model, batch)
            loss = criterion(pred, batch["target"])

            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimiser.step()
            scheduler.step()
            step += 1
            running += loss.item()
            if i % log_every == 0:
                print(f"  epoch {epoch:02d} step {i:5d}/{len(loader)} "
                      f"loss {running / i:.4f} lr {scheduler.get_last_lr()[0]:.2e}")

        record = {"epoch": epoch, "train_loss": running / max(1, len(loader)),
                  "seconds": round(time.time() - started, 1)}
        for name, eval_loader in eval_loaders.items():
            scores, _, _ = evaluate(model, eval_loader, device)
            record[name] = scores
        history["epochs"].append(record)

        summary = "  ".join(
            f"{name} WAPE {record[name]['WAPE']:.4f}" for name in eval_loaders
        )
        print(f"epoch {epoch:02d}  loss {record['train_loss']:.4f}  {summary}  "
              f"({record['seconds']:.0f}s)")

        checkpoint_blob = {
            "state_dict": model.state_dict(),
            "train_config": asdict(cfg),
            "tft_config": asdict(model.cfg),
            "arch": cfg.arch,
            "preprocessor": panel.preprocessor.state_dict() if panel.preprocessor else None,
            "fit_steps": panel.fit_steps,
            "epoch": epoch,
        }
        if cfg.save_epochs:
            torch.save(
                {**checkpoint_blob, "val_wape": record["val"]["WAPE"]},
                out_dir / f"epoch_{epoch:02d}.pt",
            )

        selection = record.get("val", {}).get("WAPE", float("inf"))
        if selection < best_wape:
            best_wape = selection
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "train_config": asdict(cfg),
                    "tft_config": asdict(model.cfg),
                    "arch": cfg.arch,
                    "preprocessor": (
                        panel.preprocessor.state_dict() if panel.preprocessor else None
                    ),
                    "fit_steps": panel.fit_steps,
                    "epoch": epoch,
                    "val_wape": best_wape,
                },
                out_dir / "best.pt",
            )
            print(f"  -> new best WAPE {best_wape:.4f}, checkpoint saved")

        (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    checkpoint = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    history["best_val_wape"] = best_wape
    history["best_epoch"] = checkpoint["epoch"]
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    return model, history
