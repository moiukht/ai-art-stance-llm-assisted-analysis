from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8f8e88"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

SUB_COLORS = {"DefendingAIArt": BLUE, "ArtistHate": ORANGE, "aiwars": AQUA, "antiai": ORANGE}
STANCE_COLORS = {"PRO_AI": BLUE, "ANTI_AI": ORANGE, "NEUTRAL": GREY}
SUB_MARKERS = {"DefendingAIArt": "o", "ArtistHate": "s", "aiwars": "D", "antiai": "s"}

DIVERGING = LinearSegmentedColormap.from_list("blue_grey_orange", [BLUE, "#f3f2ee", ORANGE])
SEQUENTIAL = LinearSegmentedColormap.from_list("blue_seq", ["#f7f9fc", "#9ec5f4", "#2a78d6", "#104281"])


def setup_style():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.labelcolor": INK2, "axes.edgecolor": "#b9b8b2", "axes.linewidth": 0.8,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "legend.frameon": False, "axes.axisbelow": True,
    })


def sub_label(sub: str) -> str:
    return f"r/{sub}"


def pretty(label: str) -> str:
    if label in SUB_COLORS:
        return sub_label(label)
    special = {"PRO_AI": "Pro-AI", "ANTI_AI": "Anti-AI", "NEUTRAL": "Neutral"}
    if label in special:
        return special[label]
    return label.replace("_", " ").capitalize() if label.isupper() else label


def save(fig, name: str, fig_dir: Path):
    path = Path(fig_dir) / f"{name}.png"
    fig.savefig(path)
    print(f"saved figure: outputs/figures/{path.name}")
    return path


def dot_plot(shares: pd.DataFrame, group_col: str, cat_col: str, cat_order, group_order,
             colors: dict, title: str, xlabel: str = "Share of comments (%)", markers=None,
             xmin: float | None = 0):
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(cat_order) + 1.3))
    k = len(group_order)
    offsets = np.linspace(-0.22, 0.22, k) if k > 1 else [0]
    for off, g in zip(offsets, group_order):
        d = shares[shares[group_col] == g].set_index(cat_col).reindex(cat_order)
        y = np.arange(len(cat_order)) + off
        ax.errorbar(d["pct"], y, xerr=[d["pct"] - d["ci_low"], d["ci_high"] - d["pct"]],
                    fmt=(markers or {}).get(g, "o"), ms=6, color=colors.get(g, GREY),
                    ecolor=colors.get(g, GREY), elinewidth=1.4, capsize=0,
                    label=pretty(g))
    ax.set_yticks(range(len(cat_order)))
    ax.set_yticklabels([pretty(c) for c in cat_order])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    if xmin is not None:
        ax.set_xlim(left=xmin)
    ax.set_title(title, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10 - 0.25 / len(cat_order)),
              ncol=min(3, k), handletextpad=0.4, columnspacing=1.6)
    return fig, ax


def heatmap(df: pd.DataFrame, title: str, cmap=DIVERGING, center: float | None = 0,
            fmt: str = "{:.1f}", cbar_label: str = "", vmax: float | None = None):
    """Annotated heatmap; with `center` set the colour scale is symmetric around it, as residuals need."""
    fig, ax = plt.subplots(figsize=(1.1 * df.shape[1] + 2.6, 0.45 * df.shape[0] + 1.4))
    vals = df.values.astype(float)
    if center is not None:
        m = vmax or np.nanmax(np.abs(vals)) or 1
        im = ax.imshow(vals, cmap=cmap, vmin=center - m, vmax=center + m, aspect="auto")
    else:
        im = ax.imshow(vals, cmap=cmap, vmin=0, vmax=vmax or np.nanmax(vals), aspect="auto")
    ax.set_xticks(range(df.shape[1]))
    ax.set_xticklabels([str(c) for c in df.columns], rotation=30, ha="right")
    ax.set_yticks(range(df.shape[0]))
    ax.set_yticklabels([str(i) for i in df.index])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    lim = np.nanmax(np.abs(vals)) if np.isfinite(vals).any() else 1
    for i in range(df.shape[0]):
        for j in range(df.shape[1]):
            v = vals[i, j]
            if np.isnan(v):
                continue
            strong = abs(v - (center or 0)) > 0.6 * lim
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8.5,
                    color="white" if strong else INK)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label(cbar_label)
    cb.outline.set_visible(False)
    ax.set_title(title, loc="left")
    return fig, ax
