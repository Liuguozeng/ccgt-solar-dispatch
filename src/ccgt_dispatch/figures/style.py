"""Typography, colors and export settings for the manuscript figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, to_rgb
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath
from scipy.stats import gaussian_kde

# === Immutable Cross-Manuscript Palette ===
CHARCOAL = "#1E2A34"  # Net system outcomes, primary academic ink, headings, axes
SLATE_DARK = "#364857"  # Strong structural neutral
SLATE = "#5F707D"  # Historical baselines, Hold, overnight reference
MUTE = "#6B7A86"  # Subtitles, secondary annotations
MIST = "#CFD8E0"  # Subtle borders, inactive elements
RULE = "#DCE3E9"  # Hairline grid / divider
SURFACE = "#F4F7FA"  # Soft neutral panel card fill
WHITE = "#FFFFFF"

# Nordic Fjord-Blue Family (Thermal conservation, 2+0 consolidation, CO2, EquivGrey-Net, Dual flexibility)
FJORD_DEEP = "#1B4361"
FJORD = "#285B7E"
FJORD_MID = "#5C88A8"
FJORD_ICE = "#A6C2D7"
FJORD_TINT = "#EAF1F7"

# Dusty Rose-Coral Family ([13:00, 18:00) LST window, Restart NOx, 1+1/Single lock, Conflict)
ROSE_DEEP = "#943B44"
ROSE = "#B85860"
ROSE_MID = "#D48890"
ROSE_BLUSH = "#EBC7CB"
ROSE_TINT = "#F9EDEF"

# Warm Slate-Ochre Accent (External BA grid replacement contribution, price transition knees, hinges)
OCHRE_DEEP = "#8F6128"
OCHRE = "#C08B4E"
OCHRE_TINT = "#FBF5EC"


def tint(hex_color: str, alpha_mix: float = 0.25) -> tuple[float, float, float]:
    """Blend hex_color toward white by (1 - alpha_mix) in RGB."""
    r, g, b = to_rgb(hex_color)
    a = float(np.clip(alpha_mix, 0.0, 1.0))
    return (1.0 - a + a * r, 1.0 - a + a * g, 1.0 - a + a * b)


CMAP_FJORD = LinearSegmentedColormap.from_list(
    "fjord_seq", [WHITE, "#EDF3F8", "#C4D8E8", "#7BA2BE", "#285B7E", "#173954"], N=256
)
CMAP_ROSE = LinearSegmentedColormap.from_list(
    "rose_seq", [WHITE, "#FAF0F1", "#EED0D4", "#D68E95", "#B85860", "#89323B"], N=256
)
CMAP_FJORD_ROSE = LinearSegmentedColormap.from_list(
    "fjord_rose_div",
    ["#1B4361", "#285B7E", "#7CA3BF", "#EAF1F7", "#FFFFFF", "#F9EDEF", "#E1A4AA", "#B85860", "#8D333C"],
    N=256,
)


def make_zero_norm(vmin: float, vmax: float) -> TwoSlopeNorm:
    lo = min(float(vmin), -1e-3)
    hi = max(float(vmax), 1e-3)
    return TwoSlopeNorm(vmin=lo, vcenter=0.0, vmax=hi)


def apply_editorial_rcparams() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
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


def make_plate(title: str, subtitle: str, width: float = 7.48, height: float = 7.45) -> plt.Figure:
    apply_editorial_rcparams()
    fig = plt.figure(figsize=(width, height), facecolor=WHITE)
    fig.text(0.030, 0.968, title, fontsize=10.3, fontweight="bold", color=CHARCOAL, va="top", ha="left")
    fig.text(0.030, 0.940, subtitle, fontsize=7.25, color=MUTE, va="top", ha="left")
    line = mpl.lines.Line2D([0.030, 0.970], [0.923, 0.923], transform=fig.transFigure, color=RULE, lw=0.75)
    fig.add_artist(line)
    return fig


def panel_header(fig: plt.Figure, x: float, y: float, letter: str, title: str, subtitle: str = "") -> None:
    fig.text(x, y, letter, fontsize=9.2, fontweight="bold", color=FJORD_DEEP, va="top", ha="left")
    fig.text(x + 0.021, y, title, fontsize=8.1, fontweight="bold", color=CHARCOAL, va="top", ha="left")
    if subtitle:
        fig.text(x + 0.021, y - 0.020, subtitle, fontsize=6.45, color=MUTE, va="top", ha="left")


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


def save_plate(fig: plt.Figure, stem: Path, dpi: int = 450) -> list[Path]:
    """Save the plate in its two vector formats and as a high-resolution raster."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [stem.with_suffix(ext) for ext in (".pdf", ".svg", ".png")]
    try:
        for path in paths:
            options = {"dpi": dpi, "metadata": {"Software": None}} if path.suffix == ".png" else {}
            fig.savefig(path, bbox_inches="tight", pad_inches=0.06, facecolor=WHITE, **options)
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
    """Smooth half-eye density ONLY when sample support >= 10 distinct clusters/units."""
    s = np.asarray(samples, dtype=float)
    s = s[np.isfinite(s)]
    if len(s) < 8:
        return (np.nan, np.nan, np.nan)
    q025, q16, q50, q84, q975 = np.quantile(s, [0.025, 0.16, 0.50, 0.84, 0.975])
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
        ax.plot([q16, q84], [y_base, y_base], color=color, lw=2.3, solid_capstyle="round", zorder=5)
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


def draw_manifold_glyph(
    ax: plt.Axes,
    cx: float,
    cy: float,
    blocks: list[tuple[int, int]],
    w: float = 0.36,
    h: float = 0.72,
    active_color: str = FJORD,
) -> None:
    """Draw crisp vector CT->HRSG->ST block manifold schematic."""
    n_blk = len(blocks)
    gap = w * 0.14 if n_blk > 1 else 0.0
    bw = (w - gap * (n_blk - 1)) / n_blk
    x_start = cx - 0.5 * w
    for bi, (k_on, n_tot) in enumerate(blocks):
        bx = x_start + bi * (bw + gap)
        by = cy - 0.5 * h
        blk_on = k_on > 0
        ax.add_patch(
            FancyBboxPatch(
                (bx, by),
                bw,
                h,
                boxstyle="round,pad=0.01,rounding_size=0.04",
                facecolor=SURFACE if blk_on else WHITE,
                edgecolor=active_color if blk_on else MIST,
                lw=0.85 if blk_on else 0.60,
                zorder=3,
            )
        )
        ct_w = bw * 0.36
        ct_h = (h * 0.68) / max(n_tot, 1)
        for ti in range(n_tot):
            ty = by + h * 0.14 + ti * (ct_h * 1.12)
            is_on = ti < k_on
            ax.add_patch(
                Rectangle(
                    (bx + bw * 0.08, ty),
                    ct_w,
                    ct_h * 0.82,
                    facecolor=active_color if is_on else WHITE,
                    edgecolor=active_color if is_on else MIST,
                    lw=0.65,
                    zorder=4,
                )
            )
            st_x = bx + bw * 0.76
            st_y = cy
            ax.plot(
                [bx + bw * 0.08 + ct_w, st_x - bw * 0.12],
                [ty + 0.41 * ct_h, st_y],
                color=active_color if is_on else MIST,
                lw=0.75 if is_on else 0.45,
                zorder=3,
            )
        ax.add_patch(
            Circle(
                (bx + bw * 0.76, cy),
                radius=min(bw * 0.14, h * 0.22),
                facecolor=active_color if blk_on else WHITE,
                edgecolor=active_color if blk_on else MIST,
                lw=0.70,
                zorder=4,
            )
        )
