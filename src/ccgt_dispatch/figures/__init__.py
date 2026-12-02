"""Render individual groups or the complete set of manuscript figures."""

from pathlib import Path

from . import main_figures as main
from . import supp_figures as supp

__all__ = ["render_all", "render_main_figures", "render_supp_figures", "render_graphical_abstract"]


def render_main_figures(data_dir, out_dir):
    """Write Figures 1–6 and return their PNG, PDF and SVG paths."""
    figures = (main.fig1, main.fig2, main.fig3, main.fig4, main.fig5, main.fig6)
    return [path for figure in figures for path in figure(Path(data_dir), Path(out_dir))]


def render_supp_figures(data_dir, out_dir):
    """Write Figures S1–S6."""
    figures = (supp.figS1, supp.figS2, supp.figS3, supp.figS4, supp.figS5, supp.figS6)
    return [path for figure in figures for path in figure(Path(data_dir), Path(out_dir))]


def render_graphical_abstract(data_dir, out_dir):
    """Write the graphical abstract in all three formats."""
    return supp.graphical_abstract(Path(data_dir), Path(out_dir))


def render_all(data_dir, out_dir):
    """Write the thirteen manuscript figures to out_dir."""
    return (
        render_main_figures(data_dir, out_dir)
        + render_graphical_abstract(data_dir, out_dir)
        + render_supp_figures(data_dir, out_dir)
    )
