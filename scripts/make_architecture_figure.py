"""Render the architecture diagram used in the report.

Writes a vector PDF for LaTeX and a PNG for quick inspection. Deliberately
greyscale-safe: reports get printed, so the blocks are separated by outline
weight and fill lightness rather than by hue alone.

Usage:
    python scripts/make_architecture_figure.py --out report/architecture
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# Light neutral fills with dark outlines: distinguishable in colour, still
# legible in greyscale.
INPUT_FILL = "#e8eef5"
CORE_FILL = "#f4f4f2"
ATTN_FILL = "#e6ece6"
OUT_FILL = "#f0e9e4"
EDGE = "#33383d"
ARROW = "#5a6169"

ENC_X, ENC_W = 0.60, 3.55
DEC_X, DEC_W = 4.45, 3.55
FULL_X, FULL_W = ENC_X, DEC_X + DEC_W - ENC_X


def box(ax, x, y, w, h, label, sub=None, fill=CORE_FILL, lw=1.3, fs=9):
    """Draw one rounded block with an optional smaller second line."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.045,rounding_size=0.09",
            facecolor=fill, edgecolor=EDGE, linewidth=lw,
        )
    )
    if sub:
        ax.text(x + w / 2, y + h * 0.60, label, ha="center", va="center",
                fontsize=fs, color="#1b1f24")
        ax.text(x + w / 2, y + h * 0.24, sub, ha="center", va="center",
                fontsize=fs - 2.1, color="#5a6169", style="italic")
    else:
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                fontsize=fs, color="#1b1f24")


def arrow(ax, xy_from, xy_to, style="-|>", dashed=False, lw=1.2, color=ARROW):
    """Connect two points."""
    ax.add_patch(
        FancyArrowPatch(
            xy_from, xy_to, arrowstyle=style, mutation_scale=11,
            linewidth=lw, color=color,
            linestyle=(0, (3.5, 2.5)) if dashed else "solid",
            shrinkA=1.5, shrinkB=1.5, zorder=3,
        )
    )


def main() -> None:
    """Compose and save the figure."""
    parser = argparse.ArgumentParser(description="Render the architecture figure.")
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parents[1] / "report" / "architecture")
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(9.2, 9.2))
    ax.set_xlim(-1.85, 8.55)
    ax.set_ylim(1.55, 13.5)
    ax.axis("off")

    H = 0.62  # standard block height

    # Row positions, top to bottom. Declared together so the static-context
    # rail can target rows that are drawn later.
    y_in, y_obs = 11.85, 10.98
    y_vsn, y_ctx = 9.75, 8.62
    y_lstm, y_gate, y_enr = 8.55, 7.73, 6.91
    y_att, y_ff, y_q, y_den, y_ens = 5.93, 5.03, 4.17, 3.31, 2.30

    # --- time axis banner -------------------------------------------------
    ax.text(ENC_X + ENC_W / 2, 12.95, "ENCODER  ·  past 336 h",
            ha="center", fontsize=9.5, color="#33383d", weight="bold")
    ax.text(DEC_X + DEC_W / 2, 12.95, "DECODER  ·  next 336 h",
            ha="center", fontsize=9.5, color="#33383d", weight="bold")
    ax.plot([DEC_X - 0.14, DEC_X - 0.14], [2.20, 12.75],
            color="#aab0b6", lw=1.0, linestyle=(0, (2, 3)), zorder=0)
    ax.text(DEC_X - 0.14, 2.02, "forecast origin", ha="center",
            fontsize=7.6, color="#8b9198", style="italic")

    # --- inputs -----------------------------------------------------------
    box(ax, ENC_X, y_in, ENC_W, H, "Known-future covariates",
        "19 raw + 10 masks + 2 climatology + 8 cross-series",
        fill=INPUT_FILL)
    box(ax, DEC_X, y_in, DEC_W, H, "Known-future covariates",
        "same 39 features, supplied for the horizon", fill=INPUT_FILL)

    box(ax, ENC_X, y_obs, ENC_W, H, "Observed-past",
        "normalised target + availability mask", fill=INPUT_FILL)
    ax.text(DEC_X + DEC_W / 2, y_obs + H / 2,
            "no target exists here", ha="center", va="center",
            fontsize=8.2, color="#8b9198", style="italic")

    # static inputs sit outside the time axis
    box(ax, -1.75, 10.98, 2.05, 1.49, "Static",
        "series embedding\ncapacity · zone", fill=INPUT_FILL, fs=8.6)

    # --- variable selection ----------------------------------------------
    box(ax, ENC_X, y_vsn, ENC_W, H + 0.16,
        "Variable Selection Network", "per-timestep softmax over 41 inputs")
    box(ax, DEC_X, y_vsn, DEC_W, H + 0.16,
        "Variable Selection Network", "per-timestep softmax over 39 inputs")
    arrow(ax, (ENC_X + ENC_W / 2, y_in), (ENC_X + ENC_W / 2, y_vsn + H + 0.16))
    arrow(ax, (ENC_X + ENC_W * 0.28, y_obs), (ENC_X + ENC_W * 0.28, y_vsn + H + 0.16))
    arrow(ax, (DEC_X + DEC_W / 2, y_in), (DEC_X + DEC_W / 2, y_vsn + H + 0.16))

    # static context box
    box(ax, -1.75, y_ctx, 2.05, 0.92, "Static context",
        "4 GRN vectors", fs=8.6)
    arrow(ax, (-0.72, 10.98), (-0.72, y_ctx + 0.92))

    # A single rail down the left margin, branching where the context is used,
    # rather than three diagonals crossing the whole figure.
    rail = 0.42
    targets = [(y_vsn + 0.39, "selection"), (y_lstm + H / 2, "LSTM state"),
               (y_enr + H / 2, "enrichment")]
    ax.plot([rail, rail], [targets[-1][0], y_ctx + 0.46], color=ARROW,
            lw=1.0, linestyle=(0, (3.5, 2.5)), zorder=2)
    arrow(ax, (0.30, y_ctx + 0.46), (rail, y_ctx + 0.46), style="-", dashed=True, lw=1.0)
    for ytgt, _ in targets:
        arrow(ax, (rail, ytgt), (ENC_X - 0.04, ytgt), dashed=True, lw=1.0)

    # --- seq2seq ----------------------------------------------------------
    box(ax, ENC_X, y_lstm, ENC_W, H, "LSTM encoder")
    box(ax, DEC_X, y_lstm, DEC_W, H, "LSTM decoder")
    arrow(ax, (ENC_X + ENC_W / 2, y_vsn), (ENC_X + ENC_W / 2, y_lstm + H))
    arrow(ax, (DEC_X + DEC_W / 2, y_vsn), (DEC_X + DEC_W / 2, y_lstm + H))
    arrow(ax, (ENC_X + ENC_W, y_lstm + H / 2), (DEC_X, y_lstm + H / 2))
    ax.text((ENC_X + ENC_W + DEC_X) / 2, y_lstm - 0.18, "state",
            ha="center", va="top", fontsize=7.2, color="#8b9198", style="italic")

    box(ax, FULL_X, y_gate, FULL_W, H, "Gated skip connection + layer norm")
    arrow(ax, (ENC_X + ENC_W / 2, y_lstm), (ENC_X + ENC_W / 2, y_gate + H))
    arrow(ax, (DEC_X + DEC_W / 2, y_lstm), (DEC_X + DEC_W / 2, y_gate + H))

    box(ax, FULL_X, y_enr, FULL_W, H, "Static enrichment")
    arrow(ax, (FULL_X + FULL_W / 2, y_gate), (FULL_X + FULL_W / 2, y_enr + H))

    # --- attention --------------------------------------------------------
    box(ax, FULL_X, y_att, FULL_W, H + 0.16,
        "Interpretable multi-head attention",
        "decoder queries attend over the whole window · value shared across heads",
        fill=ATTN_FILL)
    arrow(ax, (FULL_X + FULL_W / 2, y_enr), (FULL_X + FULL_W / 2, y_att + H + 0.16))

    box(ax, DEC_X, y_ff, DEC_W, H, "Position-wise feed-forward")
    arrow(ax, (DEC_X + DEC_W / 2, y_att), (DEC_X + DEC_W / 2, y_ff + H))

    box(ax, DEC_X, y_q, DEC_W, H, "Quantile heads",
        "q = 0.1 / 0.5 / 0.9", fill=OUT_FILL)
    arrow(ax, (DEC_X + DEC_W / 2, y_ff), (DEC_X + DEC_W / 2, y_q + H))

    box(ax, DEC_X, y_den, DEC_W, H, "De-normalise, then pinball loss",
        "loss in raw units so q=0.5 tracks WAPE", fill=OUT_FILL)
    arrow(ax, (DEC_X + DEC_W / 2, y_q), (DEC_X + DEC_W / 2, y_den + H))

    # --- ensemble ---------------------------------------------------------
    box(ax, ENC_X, y_ens, FULL_W, H + 0.10,
        "Final forecast  =  0.88 × mean(4 TFT seeds)  +  0.12 × gradient boosting",
        fill=OUT_FILL, lw=1.5)
    arrow(ax, (DEC_X + DEC_W / 2, y_den), (DEC_X + DEC_W / 2, y_ens + H + 0.10), lw=1.5)

    ax.text(-1.75, 1.92,
            "Dashed arrows carry the static context into variable selection, the LSTM\n"
            "initial state and the enrichment layer. All 336 hourly steps are emitted in\n"
            "a single pass; the horizon is never rolled out autoregressively.",
            fontsize=7.8, color="#5a6169", va="top")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{args.out}.{ext}", bbox_inches="tight",
                    dpi=200 if ext == "png" else None)
        print(f"wrote {args.out}.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    main()
