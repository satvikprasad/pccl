"""Bar chart comparing this reproduction's speedups with the values read off the paper's figure."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPRODUCTION = "#257de0"  # categorical slot 1
PAPER = "#f47230"  # categorical slot 2
TEXT = "#1f1f1f"
MUTED = "#6b6b6b"


def speedup_bars(
    path: Path, title: str, xlabel: str, labels: Sequence[str], ours: Sequence[float], paper: Sequence[float]
) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    x = range(len(labels))
    width = 0.38
    gap = 0.02  # surface gap between adjacent bars
    ours_bars = ax.bar([i - width / 2 - gap / 2 for i in x], ours, width, color=REPRODUCTION, label="satvikprasad/pccl")
    ax.bar([i + width / 2 + gap / 2 for i in x], paper, width, color=PAPER, label="Paper (read from figure)")
    ax.bar_label(ours_bars, fmt="%.2f", padding=2, fontsize=8, color=TEXT)

    ax.axhline(1.0, color=MUTED, linewidth=1, linestyle="--")
    ax.text(len(labels) - 0.5, 1.0, " Direct", va="bottom", ha="right", fontsize=8, color=MUTED)
    ax.set_xticks(list(x), labels)
    ax.set_xlabel(xlabel, color=TEXT)
    ax.set_ylabel("All-to-All bandwidth\nnormalised to Direct", color=TEXT)
    ax.set_title(title, color=TEXT, loc="left", fontsize=11)
    ax.set_ylim(0, max(max(ours), max(paper)) * 1.18)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
