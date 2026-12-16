"""Shared look of the forecast-interval paper figures.

Width, typography, panel letters and titles, grid, bar outlines and the blue
prediction palette follow ``sources_effects_additive`` (see
``visualize_claude_sources_methods.py``) and ``predictions_vs_observations``
(``visualize_predictions_vs_observations.py``), so that figures built with these
helpers print at the same scale when set to one text width.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.transforms import offset_copy

# Saved with a tight bounding box this is about as wide as the reference figure.
FIGURE_WIDTH = 19.93

BASE_FONT_SIZE = 15
TITLE_FONT_SIZE = 16
AXIS_LABEL_FONT_SIZE = 17
TICK_FONT_SIZE = 14
LEGEND_FONT_SIZE = 14
SECONDARY_FONT_SIZE = 11
PANEL_LETTER_FONT_SIZE = 18
PANEL_TITLE_PAD = 20
GRID_ALPHA = 0.18
LEGEND_GAP = 0.008

PREDICTION = "#0072B2"
INTERVAL_50 = "#B3D5E8"        # PREDICTION at 30 % on white
INTERVAL_90 = "#E5F0F6"
OBSERVATION = "black"
BAR_EDGE = "0.35"
BAR_EDGE_WIDTH = 0.8
SECONDARY_TEXT = "0.35"

# A forecast is drawn as a whisker over its 90 % interval, a box over its 50 %
# interval and an open circle at its median, the point-estimate marker of the
# reference figure.  The observation is a black bar across the forecasts it
# scores.
WHISKER_WIDTH = 1.6
BOX_EDGE_WIDTH = 1.2
MEDIAN_SIZE = 42
MEDIAN_EDGE_WIDTH = 1.6
OBSERVED_WIDTH = 2.6
INTERVAL_FILL_SHARE = 0.3

RC = {
    "font.size": BASE_FONT_SIZE,
    "axes.titlesize": TITLE_FONT_SIZE,
    "axes.titleweight": "bold",
    "axes.labelsize": AXIS_LABEL_FONT_SIZE,
    "xtick.labelsize": TICK_FONT_SIZE,
    "ytick.labelsize": TICK_FONT_SIZE,
    "legend.fontsize": LEGEND_FONT_SIZE,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.linewidth": 2.2,
    "lines.markersize": 7,
    "savefig.dpi": 220,
    "svg.fonttype": "none",
}


def tint(color: str, share: float = INTERVAL_FILL_SHARE) -> str:
    """``color`` mixed with white, keeping ``share`` of the colour."""
    rgb = mcolors.to_rgb(color)
    return mcolors.to_hex([share * c + (1 - share) for c in rgb])


def draw_forecast_interval(ax: plt.Axes, x: float, width: float, row, *,
                           color: str = PREDICTION, fill: str | None = None) -> None:
    """Whisker (90 %), box (50 %) and open-circle median at ``x``.

    ``row`` needs ``lo90``, ``lo50``, ``median``, ``hi50`` and ``hi90``.
    """
    ax.vlines(x, row["lo90"], row["hi90"], color=color, lw=WHISKER_WIDTH, zorder=2)
    ax.add_patch(Rectangle(
        (x - width / 2, row["lo50"]), width, row["hi50"] - row["lo50"],
        facecolor=fill or tint(color), edgecolor=color, lw=BOX_EDGE_WIDTH, zorder=3,
    ))
    ax.scatter(x, row["median"], s=MEDIAN_SIZE, facecolor="white", edgecolor=color,
               linewidth=MEDIAN_EDGE_WIDTH, zorder=5)


def draw_observed(ax: plt.Axes, left: float, right: float, value: float) -> None:
    if value == value:      # not NaN: pending targets have no observation
        ax.hlines(value, left, right, color=OBSERVATION, lw=OBSERVED_WIDTH, zorder=4)


def interval_legend_handles(color: str = PREDICTION, fill: str | None = None) -> list:
    """Legend entries explaining :func:`draw_forecast_interval`."""
    return [
        Line2D([0], [0], color=OBSERVATION, lw=OBSERVED_WIDTH, label="Observed"),
        Line2D([0], [0], ls="none", marker="o", markersize=8, markerfacecolor="white",
               markeredgecolor=color, markeredgewidth=MEDIAN_EDGE_WIDTH,
               label="Predicted median"),
        Patch(facecolor=fill or tint(color), edgecolor=color, lw=BOX_EDGE_WIDTH,
              label="50% prediction interval"),
        Line2D([0], [0], color=color, lw=WHISKER_WIDTH, label="90% prediction interval"),
    ]


def style_value_axis(ax: plt.Axes) -> None:
    """Faint horizontal grid behind the data, as in the reference figure."""
    ax.grid(axis="y", alpha=GRID_ALPHA)
    ax.set_axisbelow(True)


def add_panel_letters(fig: plt.Figure, axes: list[plt.Axes]) -> None:
    """Bold a), b), ... in the given order, on the panel-title baseline."""
    for letter, ax in zip("abcdefghijklmnopqrstuvwxyz", axes):
        transform = offset_copy(ax.transAxes, fig=fig, y=PANEL_TITLE_PAD, units="points")
        fig.text(0, 1, f"{letter})", transform=transform, ha="left", va="baseline",
                 fontsize=PANEL_LETTER_FONT_SIZE, fontweight="bold")


def legend_top(fig: plt.Figure, axes: list[plt.Axes]) -> float:
    """Figure-fraction y just below everything drawn for ``axes``."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    lowest = min(ax.get_tightbbox(renderer).y0 for ax in axes)
    return fig.transFigure.inverted().transform((0, lowest))[1] - LEGEND_GAP


def add_legend(fig: plt.Figure, handles: list, x: float, y: float, ncol: int = 1) -> None:
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(x, y),
               bbox_transform=fig.transFigure, frameon=False, ncol=ncol,
               fontsize=LEGEND_FONT_SIZE, columnspacing=1.25, handlelength=2.0)


def save_png(fig: plt.Figure, stem: Path) -> list[Path]:
    """Save a PNG with the reference's resolution and tight box."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    path = stem.with_suffix(".png")
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return [path]
