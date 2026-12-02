"""Typography, colors and export settings for the manuscript figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, to_rgb
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from scipy.stats import gaussian_kde

# Figure palette
CHARCOAL = "#1E2A34"  # Headings, axes, net system outcomes
SLATE_DARK = "#364857"  # Strong structural neutral
SLATE = "#5F707D"  # Historical baselines, Hold, overnight reference
MUTE = "#6B7A86"  # Secondary annotations
MIST = "#CFD8E0"  # Subtle borders, inactive elements
RULE = "#DCE3E9"  # Hairline grid / divider
SURFACE = "#F4F7FA"  # Soft neutral panel card fill
WHITE = "#FFFFFF"

# Blue tones
FJORD_DEEP = "#1B4361"
FJORD = "#285B7E"
FJORD_MID = "#5C88A8"
FJORD_ICE = "#A6C2D7"
FJORD_TINT = "#EAF1F7"

# Rose tones
ROSE_DEEP = "#943B44"
ROSE = "#B85860"
ROSE_MID = "#D48890"
ROSE_BLUSH = "#EBC7CB"
ROSE_TINT = "#F9EDEF"

# Accent and neutral tones
OCHRE_DEEP = "#8F6128"
OCHRE = "#C08B4E"
OCHRE_TINT = "#FBF5EC"


def tint(hex_color: str, alpha_mix: float = 0.25) -> tuple[float, float, float]:
    """Blend hex_color toward white by (1 - alpha_mix) in RGB."""
    r, g, b = to_rgb(hex_color)
    a = float(np.clip(alpha_mix, 0.0, 1.0))
    return (1.0 - a + a * r, 1.0 - a + a * g, 1.0 - a + a * b)


CMAP_FJORD = LinearSegmentedColormap.from_list(
    "fjord_seq", [WHITE, FJORD_TINT, FJORD_ICE, FJORD_MID, FJORD, FJORD_DEEP], N=256
)
CMAP_ROSE = LinearSegmentedColormap.from_list(
    "rose_seq", [WHITE, ROSE_TINT, ROSE_BLUSH, ROSE_MID, ROSE, ROSE_DEEP], N=256
)
CMAP_FJORD_ROSE = LinearSegmentedColormap.from_list(
    "fjord_rose_div",
    [FJORD_DEEP, FJORD, FJORD_ICE, FJORD_TINT, WHITE, ROSE_TINT, ROSE_BLUSH, ROSE, ROSE_DEEP],
    N=256,
)


def make_zero_norm(vmin: float, vmax: float) -> TwoSlopeNorm:
    lo = min(float(vmin), -1e-3)
    hi = max(float(vmax), 1e-3)
    return TwoSlopeNorm(vmin=lo, vcenter=0.0, vmax=hi)


def apply_figure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "ccgt-solar-dispatch",
            "axes.edgecolor": SLATE,
            "axes.linewidth": 0.65,
            "axes.labelcolor": CHARCOAL,
            "xtick.color": CHARCOAL,
            "ytick.color": CHARCOAL,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
            "text.color": CHARCOAL,
            "figure.facecolor": WHITE,
            "axes.facecolor": WHITE,
            "savefig.facecolor": WHITE,
        }
    )


def create_figure(width: float = 7.48, height: float = 7.45) -> plt.Figure:
    apply_figure_style()
    return plt.figure(figsize=(width, height), facecolor=WHITE)


def panel_header(fig: plt.Figure, x: float, y: float, letter: str, title: str) -> None:
    fig.text(x, y, letter, fontsize=10.2, fontweight="bold", color=FJORD_DEEP, va="top")
    fig.text(x + 0.026, y, title, fontsize=9.0, fontweight="bold", color=CHARCOAL, va="top")


def draw_load_envelope(ax, density, limits):
    """Draw the reported quantiles and a separate frequency rug for observed load bins."""
    bins = density.drop_duplicates("load_fraction_bin").sort_values("load_fraction_bin")
    centers = 50 * (bins.load_fraction_bin + bins.load_fraction_bin_upper)
    keep = centers.between(*limits)
    bins, centers = bins[keep], centers[keep]
    # Leave gaps between nonadjacent bins with no empirical support.
    groups = centers.diff().gt(2.01).cumsum()
    for index, (_, group) in enumerate(bins.groupby(groups)):
        x = centers.loc[group.index]
        ax.fill_between(
            x, group.p10, group.p90, color=FJORD_TINT, lw=0, label="10–90%" if index == 0 else None
        )
        ax.fill_between(x, group.p25, group.p75, color=FJORD_ICE, lw=0, label="IQR" if index == 0 else None)
    ax.vlines(
        centers,
        0.012,
        0.022 + 0.035 * np.sqrt(bins.load_bin_hours / bins.load_bin_hours.max()),
        transform=ax.get_xaxis_transform(),
        colors=FJORD_MID,
        lw=0.8,
    )


def style_axis(ax: plt.Axes, grid: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SLATE)
    ax.spines["bottom"].set_color(SLATE)
    ax.spines["left"].set_linewidth(0.60)
    ax.spines["bottom"].set_linewidth(0.60)
    ax.tick_params(axis="both", labelsize=6.7, colors=CHARCOAL)
    if grid in ("both", "x"):
        ax.xaxis.grid(True, color=RULE, lw=0.45, alpha=0.85, zorder=0)
    if grid in ("both", "y"):
        ax.yaxis.grid(True, color=RULE, lw=0.45, alpha=0.85, zorder=0)
    ax.set_axisbelow(True)


def save_figure(fig: plt.Figure, stem: Path, dpi: int = 450) -> list[Path]:
    """Write PDF, SVG and high-resolution PNG files."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [stem.with_suffix(ext) for ext in (".pdf", ".svg", ".png")]
    try:
        metadata = {".png": {"Software": None}, ".pdf": {"CreationDate": None}, ".svg": {"Date": None}}
        for path in paths:
            fig.savefig(
                path,
                dpi=dpi,
                bbox_inches="tight",
                pad_inches=0.06,
                facecolor=WHITE,
                metadata=metadata[path.suffix],
            )
    finally:
        plt.close(fig)
    return paths


def draw_halfeye_horizontal(
    ax: plt.Axes,
    samples: np.ndarray,
    y_base: float,
    height: float = 0.30,
    color: str = FJORD,
    bw_adjust: float = 1.05,
    show_interval: bool = True,
) -> tuple[float, float, float]:
    """Return the median and 95% interval, or three NaNs for fewer than eight finite values.

    Draw the KDE for nonconstant samples with at least ten distinct values after rounding to six decimals.
    """
    s = np.asarray(samples, dtype=float)
    s = s[np.isfinite(s)]
    if len(s) < 8:
        return (np.nan, np.nan, np.nan)
    q025, q25, q50, q75, q975 = np.quantile(s, [0.025, 0.25, 0.50, 0.75, 0.975])
    span = max(q975 - q025, 1e-6)
    xs = np.linspace(min(s.min(), q025 - 0.15 * span), max(s.max(), q975 + 0.15 * span), 220)
    if np.std(s) > 1e-9 and len(np.unique(np.round(s, 6))) >= 10:
        kde = gaussian_kde(s, bw_method=lambda k: k.scotts_factor() * bw_adjust)
        dens = kde(xs)
        dens = dens / max(dens.max(), 1e-12) * height
        ax.fill_between(
            xs, y_base, y_base + dens, facecolor=tint(color, 0.30), edgecolor=color, lw=1.10, zorder=3
        )
    if show_interval:
        ax.plot([q025, q975], [y_base, y_base], color=CHARCOAL, lw=1.0, solid_capstyle="round", zorder=4)
        ax.plot([q25, q75], [y_base, y_base], color=color, lw=2.3, solid_capstyle="round", zorder=5)
        ax.scatter([q50], [y_base], s=20, facecolor=WHITE, edgecolor=CHARCOAL, lw=0.90, zorder=6)
    return float(q50), float(q025), float(q975)


def draw_alluvial_ribbon(
    ax: plt.Axes,
    x0: float,
    y0_bot: float,
    y0_top: float,
    x1: float,
    y1_bot: float,
    y1_top: float,
    color: str,
    alpha: float = 0.42,
    zorder: int = 2,
) -> None:
    xm = 0.5 * (x0 + x1)
    verts = [
        (x0, y0_bot),
        (xm, y0_bot),
        (xm, y1_bot),
        (x1, y1_bot),
        (x1, y1_top),
        (xm, y1_top),
        (xm, y0_top),
        (x0, y0_top),
        (x0, y0_bot),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    patch = PathPatch(MplPath(verts, codes), facecolor=color, alpha=alpha, edgecolor="none", zorder=zorder)
    ax.add_patch(patch)
