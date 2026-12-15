"""Supplementary data figures."""

from __future__ import annotations

from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from ..equiv_grey_net import parent_balanced_weight
from ..io import load_table, matched_forecasts
from ..tables import GRID, NET, STACK
from .style import (
    CHARCOAL,
    CMAP_FJORD_ROSE,
    FJORD,
    FJORD_DEEP,
    FJORD_ICE,
    FJORD_MID,
    FJORD_TINT,
    OCHRE,
    OCHRE_DEEP,
    ROSE,
    ROSE_DEEP,
    ROSE_TINT,
    RULE,
    SLATE,
    SLATE_DARK,
    WHITE,
    create_figure,
    draw_halfeye_horizontal,
    draw_load_envelope,
    make_zero_norm,
    panel_header,
    save_figure,
    style_axis,
    tint,
)


def figS1(data_dir: Path, fig_dir: Path) -> list[Path]:
    """Plot empirical heat-rate distributions and load-knot sensitivity."""
    duct = load_table(data_dir, "fig2_duct_hinge_envelopes")
    density = load_table(data_dir, "fig2_steady_bin_density")
    prof = load_table(data_dir, "figS1_duct_hinge_profile")

    fig = create_figure(width=8.2, height=7.15)

    blocks = (
        duct[["block_key", "plant_code", "online_gt_count", "duct_fired"]]
        .drop_duplicates()
        .sort_values(["duct_fired", "plant_code"])
        .to_dict("records")
    )
    for y, title in [(0.989, "Unfired blocks"), (0.679, "Duct-equipped blocks")]:
        fig.text(0.036, y, title, va="top", fontsize=7.8, color=SLATE, weight="bold")
        fig.add_artist(Line2D([0.036, 0.957], [y - 0.023] * 2, transform=fig.transFigure, color=RULE, lw=0.6))
    letters = ["a", "b", "c", "d", "e", "f"]
    for idx, rec in enumerate(blocks):
        row, column = divmod(idx, 3)
        x0 = 0.072 + column * 0.312
        y0 = 0.714 - row * 0.310
        block = int(rec["block_key"])
        plant = int(rec["plant_code"])
        units = int(rec["online_gt_count"])

        envelope = duct[(duct["block_key"] == block) & (duct["online_gt_count"] == units)]
        fired = (
            bool(envelope["duct_fired"].iloc[0])
            if not envelope.empty and "duct_fired" in envelope.columns
            else False
        )
        detail = " · sub-hinge" if plant == 55317 else ""
        panel_header(fig, x0 - 0.036, y0 + 0.239, letters[idx], f"Plant {plant} ({units} GT{detail})")
        ax = fig.add_axes([x0, y0, 0.251, 0.191])
        style_axis(ax, grid="both")

        bins = density[(density["block_key"] == block) & (density["online_gt_count"] == units)]
        draw_load_envelope(ax, bins, (38, 114))

        spline = envelope[envelope["curve"].str.contains("spline", case=False)].sort_values(
            "unit_load_fraction"
        )
        linear = envelope[envelope["curve"].str.contains("Linear", case=False)].sort_values(
            "unit_load_fraction"
        )
        if not spline.empty:
            load = spline["unit_load_fraction"].to_numpy() * 100.0
            heat_rate = spline["heat_rate_mmbtu_per_mwh"].to_numpy()
            if fired and pd.notna(spline["duct_hinge_load_fraction"].iloc[0]):
                hinge = float(spline["duct_hinge_load_fraction"].iloc[0]) * 100.0
                ax.axvspan(hinge, 114, facecolor=ROSE_TINT, alpha=0.82, zorder=0)
                ax.axvline(hinge, color=ROSE, lw=0.95, ls=":")
            ax.plot(load, heat_rate, color=FJORD, lw=1.75, label="Convex spline")
        if not linear.empty:
            ax.plot(
                linear["unit_load_fraction"] * 100.0,
                linear["heat_rate_mmbtu_per_mwh"],
                color=ROSE,
                lw=1.30,
                ls="--",
                label="Linear MSG-UC",
            )

        ax.set_xlim(38, 114)
        limits = (5.9, 9.4) if row == 0 else (6.2, 9.2)
        ax.set_ylim(limits)
        # Mark off-scale upper quartiles above the y-axis cap.
        centers = 50 * (bins.load_fraction_bin + bins.load_fraction_bin_upper)
        visible = bins[centers.between(38, 114)]
        if visible.p75.max() > limits[1]:
            peak = visible.p75.idxmax()
            x_peak = centers.at[peak]
            ax.plot(x_peak, limits[1], marker="^", color=OCHRE_DEEP, ms=4.5, clip_on=False, zorder=6)
            ax.text(
                x_peak + 4.5,
                limits[1] - 0.06,
                f"IQR peak {visible.at[peak, 'p75']:.1f}",
                color=OCHRE_DEEP,
                fontsize=6.25,
                va="top",
                weight="bold",
            )
        if row == 1:
            ax.set_xlabel("Load fraction (%)", fontsize=6.3)
        if column == 0:
            ax.set_ylabel("Heat rate (MMBtu/MWh)", fontsize=6.3)
        if idx == 0:
            handles, labels = ax.get_legend_handles_labels()
            fig.legend(
                handles,
                labels,
                loc="upper center",
                bbox_to_anchor=(0.64, 1.000),
                ncol=4,
                handlelength=1.8,
                frameon=False,
                fontsize=6.5,
            )

    # Load-knot estimates across five validation folds
    panel_header(fig, 0.036, 0.312, "g", "Sensitivity to load knots")
    ax_g1 = fig.add_axes([0.088, 0.062, 0.385, 0.166])
    ax_g2 = fig.add_axes([0.565, 0.062, 0.392, 0.166])
    style_axis(ax_g1, grid="both")
    style_axis(ax_g2, grid="both")
    for axis in (ax_g1, ax_g2):
        axis.set_ylim(33, 48)

    sub_k = prof[np.isclose(prof["u_duct"], 0.95)].copy()
    pk = (
        sub_k.groupby("interior_knot", as_index=False)["heat_mse_per_mw"]
        .agg(["mean", "std"])
        .reset_index()
        .sort_values("interior_knot")
    )
    xk_p = pk["interior_knot"].to_numpy() * 100.0
    yk_m = pk["mean"].to_numpy() * 1000.0
    yk_se = pk["std"].fillna(0.0).to_numpy() * 1000.0 / np.sqrt(5.0)
    ax_g1.fill_between(
        xk_p, yk_m - yk_se, yk_m + yk_se, facecolor=tint(FJORD, 0.16), edgecolor="none", label="±1 SE"
    )
    ax_g1.fill_between(
        xk_p,
        yk_m - 0.5 * yk_se,
        yk_m + 0.5 * yk_se,
        facecolor=tint(FJORD, 0.34),
        edgecolor="none",
        label="±0.5 SE",
    )
    ax_g1.plot(xk_p, yk_m, color=FJORD_DEEP, lw=2.0, label="5-fold mean")
    sel_idx = int(np.argmin(yk_m))
    ax_g1.axvline(float(xk_p[sel_idx]), color=OCHRE_DEEP, lw=0.95, ls="--")
    ax_g1.scatter(
        [float(xk_p[sel_idx])],
        [float(yk_m[sel_idx])],
        s=34,
        facecolor=OCHRE,
        edgecolor=CHARCOAL,
        lw=0.7,
        zorder=5,
        label="Selected knot",
    )
    ax_g1.set_xlabel("Unfired interior knot (% capacity)", fontsize=6.4)
    ax_g1.set_ylabel(r"CV Heat MSE ($\times 10^{-3}\;(\mathrm{MMBtu/h/MW})^2$)", fontsize=5.8)
    handles, labels = ax_g1.get_legend_handles_labels()
    fig.legend(
        handles, labels, frameon=False, loc="center", bbox_to_anchor=(0.522, 0.263), ncol=4, fontsize=6.4
    )

    sub_u = prof[np.isclose(prof["interior_knot"], 0.74)].copy()
    pu = (
        sub_u.groupby("u_duct", as_index=False)["heat_mse_per_mw"]
        .agg(["mean", "std"])
        .reset_index()
        .sort_values("u_duct")
    )
    xu_p = pu["u_duct"].to_numpy() * 100.0
    yu_m = pu["mean"].to_numpy() * 1000.0
    yu_se = pu["std"].fillna(0.0).to_numpy() * 1000.0 / np.sqrt(5.0)
    ax_g2.fill_between(xu_p, yu_m - yu_se, yu_m + yu_se, facecolor=tint(FJORD, 0.16), edgecolor="none")
    ax_g2.fill_between(
        xu_p, yu_m - 0.5 * yu_se, yu_m + 0.5 * yu_se, facecolor=tint(FJORD, 0.34), edgecolor="none"
    )
    ax_g2.plot(xu_p, yu_m, color=FJORD_DEEP, lw=2.0)
    ax_g2.axvline(95.0, color=OCHRE_DEEP, lw=0.95, ls="--")
    i95 = np.where(np.isclose(xu_p, 95.0))[0]
    if len(i95):
        ax_g2.scatter(
            [95.0], [float(yu_m[i95[0]])], s=34, facecolor=OCHRE, edgecolor=CHARCOAL, lw=0.7, zorder=5
        )
    ax_g2.set_xlabel("Supplemental-firing anchor $u_{\\mathrm{duct}}$ (%)", fontsize=6.4)
    ax_g2.set_ylabel(r"CV Heat MSE ($\times 10^{-3}\;(\mathrm{MMBtu/h/MW})^2$)", fontsize=5.8)

    return save_figure(fig, fig_dir / "figS1_duct_hinge_six_blocks")


def figS2(data_dir: Path, fig_dir: Path) -> list[Path]:
    """Track afternoon restart timing across nineteen quarters."""
    diu = load_table(data_dir, "fig1_diurnal_synchronization")
    qh = diu[diu["row_type"] == "quarterly_hourly"].copy()

    fig = create_figure(width=8.2, height=7.15)

    strata = [
        ("morning_06_12", "nonattainment", "a", "Morning entries · nonattainment", ROSE_DEEP),
        (
            "morning_06_12",
            "attainment_or_maintenance",
            "b",
            "Morning entries · attainment or maintenance",
            ROSE,
        ),
        ("overnight_22_05", "nonattainment", "c", "Overnight entries · nonattainment", FJORD),
        (
            "overnight_22_05",
            "attainment_or_maintenance",
            "d",
            "Overnight entries · attainment or maintenance",
            FJORD_MID,
        ),
    ]
    quarters = sorted(qh["quarter"].dropna().unique())

    key = [
        Line2D([], [], color=CHARCOAL, lw=1.5, label="Median"),
        Patch(facecolor=tint(SLATE, 0.34), label="IQR"),
        Patch(facecolor=tint(SLATE, 0.14), label="10–90%"),
        Patch(facecolor=ROSE_TINT, label="13–18 LST"),
    ]
    fig.legend(
        handles=key, loc="upper center", bbox_to_anchor=(0.5, 0.933), ncol=4, frameon=False, fontsize=6.5
    )
    for si, (ew, oz_k, let_s, ttl_s, col_s) in enumerate(strata):
        r_i, c_i = divmod(si, 2)
        x0 = 0.082 + c_i * 0.472
        y0 = 0.687 - r_i * 0.309
        panel_header(fig, x0 - 0.048, y0 + (0.283 if r_i == 0 else 0.232), let_s, ttl_s)
        ax = fig.add_axes([x0, y0, 0.398, 0.205])
        style_axis(ax, grid="both")
        ax.axvspan(13, 17.99, facecolor=ROSE_TINT, alpha=0.88, zorder=0)

        sub = qh[(qh["entry_period"] == ew) & (qh["ozone_status"] == oz_k)]
        q_curves = []
        for qn in quarters:
            sq = sub[sub["quarter"] == qn].sort_values("hour_lst")
            if len(sq) == 24 and sq["gt_reignitions"].sum() > 0:
                sh_h = 100.0 * sq["gt_reignitions"].to_numpy() / sq["gt_reignitions"].sum()
                q_curves.append(sh_h)
        if q_curves:
            arr = np.vstack(q_curves)
            hrs = np.arange(24)
            ax.fill_between(
                hrs,
                np.quantile(arr, 0.10, axis=0),
                np.quantile(arr, 0.90, axis=0),
                facecolor=tint(col_s, 0.14),
                edgecolor="none",
                zorder=2,
            )
            ax.fill_between(
                hrs,
                np.quantile(arr, 0.25, axis=0),
                np.quantile(arr, 0.75, axis=0),
                facecolor=tint(col_s, 0.34),
                edgecolor="none",
                zorder=3,
            )
            ax.plot(hrs, np.median(arr, axis=0), color=col_s, lw=1.85, zorder=4)
        ax.set_xlim(0, 23)
        ax.set_ylim(0, 33)
        if r_i == 1:
            ax.set_xticks([0, 6, 12, 18, 23], ["00", "06", "12", "18", "23"], fontsize=5.9)
            ax.set_xlabel("Restart hour (LST)", fontsize=6.6)
        else:
            ax.set_xticks([0, 6, 12, 18, 23], [])
        if c_i == 0:
            ax.set_ylabel("Hourly share (%)", fontsize=6.6)

    panel_header(fig, 0.034, 0.285, "e", "Quarterly afternoon share difference")
    ax_e = fig.add_axes([0.082, 0.072, 0.872, 0.158])
    style_axis(ax_e, grid="y")

    diffs_na, diffs_at = [], []
    for qn in quarters:
        for oz_k, out_lst in [("nonattainment", diffs_na), ("attainment_or_maintenance", diffs_at)]:
            sm = qh[
                (qh["quarter"] == qn) & (qh["entry_period"] == "morning_06_12") & (qh["ozone_status"] == oz_k)
            ]
            so = qh[
                (qh["quarter"] == qn) & (qh["entry_period"] == "overnight_22_05") & (qh["ozone_status"] == oz_k)
            ]
            pm = 100.0 * sm["afternoon_gt_reignitions"].sum() / max(sm["gt_reignitions"].sum(), 1.0)
            po = 100.0 * so["afternoon_gt_reignitions"].sum() / max(so["gt_reignitions"].sum(), 1.0)
            out_lst.append(pm - po)

    xq = np.arange(len(quarters))
    ax_e.bar(
        xq - 0.17,
        diffs_na,
        width=0.32,
        facecolor=ROSE,
        edgecolor=ROSE_DEEP,
        lw=0.5,
        label="Ozone nonattainment",
    )
    ax_e.bar(
        xq + 0.17,
        diffs_at,
        width=0.32,
        facecolor=FJORD_MID,
        edgecolor=FJORD_DEEP,
        lw=0.5,
        label="Attainment / maintenance",
    )
    ax_e.set_xticks(xq, quarters, fontsize=5.6, rotation=28, ha="right")
    ax_e.set_ylabel("Morning − Overnight (pp)", fontsize=6.6)
    ax_e.set_ylim(0, 74)
    ax_e.legend(frameon=False, fontsize=5.8, loc="upper left", ncol=2)

    return save_figure(fig, fig_dir / "figS2_quarterly_synchronization_19q")


def figS3(data_dir: Path, fig_dir: Path) -> list[Path]:
    """Compare donor support and model errors for unseen operators."""
    donor = load_table(data_dir, "fig5_donor_support_shrinkage")
    abl = matched_forecasts(load_table(data_dir, "fig5_ablation_and_conformal"))

    fig = create_figure(width=8.2, height=6.65)

    panel_header(fig, 0.03, 0.973, "a", "Historical donor support")
    ax_a1 = fig.add_axes([0.088, 0.548, 0.375, 0.349])
    ax_a2 = fig.add_axes([0.558, 0.548, 0.398, 0.349])
    style_axis(ax_a1, grid="y")
    style_axis(ax_a2, grid="both")

    donor["sup_bin"] = pd.cut(
        donor["n_donor_parents"],
        bins=[-1, 0, 1, 3, 999],
        labels=["0 parents", "1 parent", "2–3 parents", "4+ parents"],
    )
    b_ord = ["0 parents", "1 parent", "2–3 parents", "4+ parents"]
    cnts = [int((donor["sup_bin"] == b).sum()) for b in b_ord]
    xb = np.arange(len(b_ord))
    bars = ax_a1.bar(
        xb, cnts, width=0.56, color=[FJORD_ICE, FJORD_MID, FJORD, FJORD_DEEP], edgecolor=FJORD, lw=0.5
    )
    for br, cv in zip(bars, cnts):
        ax_a1.text(
            br.get_x() + 0.5 * br.get_width(),
            cv + 0.9,
            f"{cv}\n({100*cv/max(len(donor),1):.0f}%)",
            ha="center",
            va="bottom",
            fontsize=5.8,
            fontweight="bold",
            color=CHARCOAL,
        )
    ax_a1.set_xticks(xb, b_ord, fontsize=6.1)
    ax_a1.set_ylim(0, max(cnts) * 1.25)
    ax_a1.set_ylabel("Unseen block-year evaluations", fontsize=7.0)
    ax_a1.set_xlabel("Historical donor-parent count $m$", fontsize=7.0)

    m_grid = np.linspace(0, max(float(donor["n_donor_parents"].max()), 12.0), 150)
    hw_pct = 100.0 * parent_balanced_weight(m_grid)
    ax_a2.fill_between(m_grid, 0, hw_pct, facecolor=tint(FJORD, 0.16), edgecolor="none")
    ax_a2.plot(m_grid, hw_pct, color=FJORD_DEEP, lw=1.95, label=r"Parent-balanced $m/(m+24)$")
    sc_pts = donor.drop_duplicates(["hardware_cell_id", "n_donor_parents", "dependent_hardware_weight"])
    ax_a2.scatter(
        sc_pts["n_donor_parents"],
        sc_pts["dependent_hardware_weight"] * 100.0,
        s=28,
        facecolor=[
            {"0 parents": FJORD_ICE, "1 parent": FJORD_MID, "2–3 parents": FJORD, "4+ parents": FJORD_DEEP}[
                support
            ]
            for support in sc_pts.sup_bin
        ],
        edgecolor=FJORD_DEEP,
        lw=0.5,
        zorder=5,
        label="Evaluated cells",
    )
    ax_a2.annotate("4.0% cap (m=1)", (1, 4), xytext=(24, 1), textcoords="offset points",
                   va="center", color=FJORD_DEEP, fontsize=6.4,
                   arrowprops=dict(arrowstyle="-", color=FJORD, lw=0.7, shrinkB=4))
    ax_a2.set_xlabel("Distinct historical donor parents $m$", fontsize=7.0)
    ax_a2.set_ylabel("Dependent hardware weight (%)", fontsize=7.0)
    ax_a2.set_ylim(-1.5, max(float(donor["dependent_hardware_weight"].max() * 100.0) * 1.25, 38.0))
    ax_a2.legend(
        frameon=True, facecolor=WHITE, framealpha=0.90, edgecolor="none", fontsize=5.9, loc="upper left"
    )

    panel_header(fig, 0.03, 0.448, "b", "Errors by forecasting model")
    ax_b1 = fig.add_axes([0.245, 0.082, 0.325, 0.308])
    ax_b2 = fig.add_axes([0.625, 0.082, 0.332, 0.308])
    style_axis(ax_b1, grid="x")
    style_axis(ax_b2, grid="x")

    ladder = [
        ("wwsis_2", "WWSIS-2"),
        ("iso_msg_uc", "ISO MSG-UC"),
        ("static_plant", "Static Plant"),
        ("catboost", "CatBoost"),
        ("Holding and cooling only", "Holding+Cooling (A0)"),
        ("local_grey_box", "Local Grey-Box"),
        ("config_graph_spline", "ConfigGraph-Spline"),
        ("equiv_grey_net", "EquivGrey-Net"),
    ]
    s_zs = abl[
        (abl["cohort"] == "2025 unseen")
        & (abl["season_filter"] == "all")
        & (abl["scope"] == "Complete trajectories")
        & (abl["adaptation_mode"] == "zero_shot")
    ]
    s_rl = abl[
        (abl["cohort"] == "2025 unseen")
        & (abl["season_filter"] == "all")
        & (abl["scope"] == "Complete trajectories")
        & (abl["adaptation_mode"] == "rolling_30_day")
    ]

    yl = np.arange(len(ladder))
    for yi, (mk, _) in enumerate(ladder):
        rz = s_zs[s_zs["model_name"] == mk]
        rr = s_rl[s_rl["model_name"] == mk]
        cz = float(rz["hour_rmse_co2_metric_ton"].iloc[0]) if not rz.empty else np.nan
        cr = float(rr["hour_rmse_co2_metric_ton"].iloc[0]) if not rr.empty else np.nan
        nz = float(rz["hour_rmse_nox_lb"].iloc[0]) if not rz.empty else np.nan
        nr = float(rr["hour_rmse_nox_lb"].iloc[0]) if not rr.empty else np.nan

        fc_r = (
            FJORD_DEEP if mk == "equiv_grey_net" else (OCHRE if mk == "Holding and cooling only" else FJORD_MID)
        )
        ax_b1.barh(
            yi - 0.16,
            cz,
            height=0.28,
            facecolor=tint(SLATE, 0.30),
            edgecolor=SLATE,
            lw=0.5,
            label="Zero-shot" if yi == 0 else None,
        )
        ax_b1.barh(
            yi + 0.16,
            cr,
            height=0.28,
            facecolor=fc_r,
            edgecolor=CHARCOAL,
            lw=0.55,
            label="Roll 30-d" if yi == 0 else None,
        )
        if np.isfinite(cr):
            ax_b1.text(
                cr + 0.3,
                yi + 0.16,
                f"{cr:.2f}",
                va="center",
                fontsize=5.3,
                fontweight="bold" if mk in ("equiv_grey_net", "Holding and cooling only") else "normal",
                color=CHARCOAL,
            )

        ax_b2.barh(yi - 0.16, nz, height=0.28, facecolor=tint(SLATE, 0.30), edgecolor=SLATE, lw=0.5)
        ax_b2.barh(yi + 0.16, nr, height=0.28, facecolor=fc_r, edgecolor=CHARCOAL, lw=0.55)
        if np.isfinite(nr):
            ax_b2.text(
                nr + 0.8,
                yi + 0.16,
                f"{nr:.2f}",
                va="center",
                fontsize=5.3,
                fontweight="bold" if mk in ("equiv_grey_net", "Holding and cooling only") else "normal",
                color=CHARCOAL,
            )

    ax_b1.set_yticks(yl, [l[1] for l in ladder], fontsize=6.0, fontweight="bold")
    ax_b2.set_yticks(yl, [])
    ax_b1.set_xlim(0, 18.8)
    ax_b2.set_xlim(0, 138.0)
    ax_b1.set_xlabel(r"Hourly $\mathrm{CO_2}$ RMSE (t/h)", fontsize=6.7)
    ax_b2.set_xlabel(r"Hourly $\mathrm{NO_x}$ RMSE (lb/h)", fontsize=6.7)
    key = [
        Patch(facecolor=tint(SLATE, 0.30), label="Zero-shot"),
        Patch(facecolor=FJORD_MID, label="30-day rolling"),
        Patch(facecolor=FJORD_DEEP, label="Rolling · EquivGrey-Net"),
        Patch(facecolor=OCHRE, label="Rolling · Holding+Cooling"),
    ]
    fig.legend(handles=key, loc="center", bbox_to_anchor=(0.57, 0.411), frameon=False, fontsize=6.4, ncol=4)

    return save_figure(fig, fig_dir / "figS3_hardware_support_and_ablation")


def figS4(data_dir: Path, fig_dir: Path) -> list[Path]:
    """Compare hourly forecast errors against ConfigGraph-Spline."""
    forecasts = matched_forecasts(load_table(data_dir, "fig5_prospective_benchmark"))
    complete = forecasts[forecasts["scope"] == "Complete trajectories"].copy()

    fig = create_figure(width=8.2, height=7.15)

    cohorts = [
        ("2025 seen", "all", "frozen", "2025 Seen (Frozen)"),
        ("2026Q1–Q3 seen", "all", "frozen", "2026 Seen (Frozen)"),
        ("2025 unseen", "all", "zero_shot", "2025 Unseen · ZS"),
        ("2025 unseen", "all", "rolling_30_day", "2025 Unseen · Roll 30-d"),
        ("2025 unseen", "may_sep", "rolling_30_day", "2025 May–Sep · Roll 30-d"),
        ("2026Q1–Q3 unseen", "all", "zero_shot", "2026 Unseen · ZS"),
        ("2026Q1–Q3 unseen", "all", "rolling_30_day", "2026 Unseen · Roll 30-d"),
        ("2026Q1–Q3 unseen", "may_sep", "rolling_30_day", "2026 May–Sep · Roll 30-d"),
    ]
    models = [
        ("equiv_grey_net", "EquivGrey-Net", FJORD_DEEP, "o", -0.22),
        ("local_grey_box", "Local Grey-Box", FJORD_MID, "v", -0.13),
        ("catboost", "CatBoost", OCHRE, "^", -0.04),
        ("static_plant", "Static Plant", SLATE, "P", 0.04),
        ("iso_msg_uc", "ISO MSG-UC", ROSE, "s", 0.13),
        ("wwsis_2", "WWSIS-2", ROSE_DEEP, "D", 0.22),
    ]

    def marker_style(color, marker):
        hollow = marker == "D"
        size = 3.1 if hollow else (4.2 if marker == "o" else 3.6)
        return dict(
            marker=marker,
            ms=size,
            ls="",
            mfc=WHITE if hollow else color,
            mec=color if hollow else WHITE,
            mew=0.65 if hollow else 0.3,
        )

    for index, (metric, letter, title, top, bounds, unit) in enumerate(
        [
            (
                "hour_rmse_co2_metric_ton",
                "a",
                r"Hourly $\mathbf{CO_2}$ forecast errors",
                0.973,
                [0.223, 0.550, 0.568, 0.331],
                "t/h",
            ),
            (
                "hour_rmse_nox_lb",
                "b",
                r"Hourly $\mathbf{NO_x}$ forecast errors",
                0.456,
                [0.223, 0.065, 0.568, 0.317],
                "lb/h",
            ),
        ]
    ):
        panel_header(fig, 0.03, top, letter, title)
        ax = fig.add_axes(bounds)
        style_axis(ax, grid="x")
        ax.set_xscale("symlog", linthresh=25.0, linscale=1.0)
        ax.axvline(0.0, color=CHARCOAL, lw=0.95, zorder=3)
        ax.axvspan(-45, 0, facecolor=FJORD_TINT, alpha=0.45, zorder=0)

        rows = np.arange(len(cohorts))[::-1]
        ax.hlines(rows, 0, 1, transform=ax.get_yaxis_transform(), color=RULE, lw=0.6)
        ax.text(
            1.04,
            1.01,
            f"EquivGrey-Net vs Spline\n({unit})",
            va="bottom",
            transform=ax.transAxes,
            fontsize=6.5,
            weight="bold",
        )
        ax.text(
            0,
            1.01,
            "← Better  |  Worse →",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            color=SLATE,
            fontsize=6.7,
        )
        for y, (cohort, season, mode, _) in zip(rows, cohorts):
            sample = complete[
                (complete["cohort"] == cohort)
                & (complete["season_filter"] == season)
                & (complete["adaptation_mode"] == mode)
            ]
            spline = sample[sample["model_name"] == "config_graph_spline"]
            if spline.empty:
                continue
            baseline = float(spline[metric].iloc[0])
            grey = sample[sample["model_name"] == "equiv_grey_net"]
            error = float(grey[metric].iloc[0]) if not grey.empty else np.nan
            for model, _, color, marker, dy in models:
                result = sample[sample["model_name"] == model]
                if not result.empty:
                    value = float(result[metric].iloc[0])
                    change = float(100.0 * (value - baseline) / max(baseline, 1e-6))
                    ax.plot(change, y + dy, zorder=4, **marker_style(color, marker))
            if np.isfinite(error):
                err_s, base_s = f"{error:.2f}", f"{baseline:.2f}"
                if err_s == base_s:
                    margin_weight, margin_color = "normal", SLATE_DARK
                elif error < baseline:
                    margin_weight, margin_color = "bold", FJORD_DEEP
                else:
                    margin_weight, margin_color = "normal", ROSE_DEEP
                ax.text(
                    1.04,
                    y,
                    f"{err_s} vs {base_s}",
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    ha="left",
                    fontsize=6.5,
                    weight=margin_weight,
                    color=margin_color,
                    clip_on=False,
                )

        ax.set_yticks(rows, [r[3] for r in cohorts], fontsize=5.8)
        ax.set_xlim(-38, 250)
        ax.set_xticks(
            [-30, -15, 0, 15, 30, 80, 180], ["−30", "−15", "0", "15", "30", "80", "180"], fontsize=5.5
        )
        ax.minorticks_off()
        ax.set_xlabel("RMSE change relative to spline (%)", fontsize=6.3)
        if index == 0:
            leg_handles = [
                Line2D([], [], label=label, **marker_style(color, marker))
                for _, label, color, marker, _ in models
            ]
            ax.legend(
                handles=leg_handles,
                frameon=False,
                fontsize=6.0,
                loc="lower right",
                bbox_to_anchor=(1.00, 1.078),
                ncol=6,
                columnspacing=0.55,
                handlelength=1.0,
            )

    return save_figure(fig, fig_dir / "figS4_full_benchmark_dot_matrix")


def figS5(data_dir: Path, fig_dir: Path) -> list[Path]:
    """Show balancing-authority marginal emissions by hour and region."""
    ba_df = load_table(data_dir, "figS5_ba_marginal_emissions_atlas")

    fig = create_figure(width=8.2, height=7.05)

    panel_header(fig, 0.03, 0.972, "a", "Warm-season marginal emissions")
    ax_h = fig.add_axes([0.115, 0.440, 0.610, 0.430])
    ax_r = fig.add_axes([0.742, 0.440, 0.212, 0.430])
    style_axis(ax_r, grid="x")

    cm = ba_df[(ba_df["row_type"] == "ba_cems_marginal") & (ba_df["summer"] == 1)].copy()
    if cm.empty:
        cm = ba_df[ba_df["row_type"] == "ba_cems_marginal"].copy()
    ba_act = cm.groupby("ba", as_index=False)["ccgt_gross_mwh"].sum()
    neg_bas = set(cm[cm["nox_lb_per_mwh"] < 0]["ba"].unique())
    top_set = list(ba_act.sort_values("ccgt_gross_mwh", ascending=False).head(20)["ba"])
    for nb in sorted(neg_bas):
        if nb not in top_set and len(top_set) < 24:
            top_set.append(nb)
    if len(top_set) < 24:
        for b_extra in ba_act.sort_values("ccgt_gross_mwh", ascending=False)["ba"]:
            if b_extra not in top_set and len(top_set) < 24:
                top_set.append(b_extra)

    aft_sub = (
        cm[cm["local_hour"].between(13, 17) & cm["ba"].isin(top_set)].groupby("ba")["nox_lb_per_mwh"].median()
    )
    ba_order = aft_sub.sort_values(ascending=False).index.tolist()

    mat_ba = np.zeros((len(ba_order), 24))
    aft_meds = []
    for bi, b_code in enumerate(ba_order):
        sb = cm[cm["ba"] == b_code]
        piv = sb.groupby("local_hour")["nox_lb_per_mwh"].median()
        for hr in range(24):
            mat_ba[bi, hr] = float(piv.get(hr, np.nanmedian(piv.values)))
        aft_meds.append(float(np.nanmedian(mat_ba[bi, 13:18])))

    norm_z = make_zero_norm(vmin=min(float(mat_ba.min()), -0.60), vmax=min(max(float(mat_ba.max()), 1.5), 2.2))
    im = ax_h.imshow(
        np.clip(mat_ba, norm_z.vmin, norm_z.vmax),
        aspect="auto",
        cmap=CMAP_FJORD_ROSE,
        norm=norm_z,
        interpolation="nearest",
    )
    fig.legend(
        handles=[
            Line2D([], [], ls="", marker="o", color=FJORD_DEEP, markersize=3, label="Negative slope"),
            Line2D([], [], ls="--", lw=0.9, color=ROSE_DEEP, label="Afternoon window"),
        ],
        loc="center",
        bbox_to_anchor=(0.74, 0.911),
        ncol=2,
        frameon=False,
        fontsize=6.4,
    )
    neg_y, neg_x = np.where(mat_ba < 0.0)
    if len(neg_x) > 0:
        ax_h.scatter(neg_x, neg_y, s=8, marker="o", facecolor=FJORD_DEEP, edgecolor=WHITE, lw=0.35, zorder=5)
    ax_h.axvline(12.5, color=ROSE_DEEP, lw=1.1, ls="--")
    ax_h.axvline(17.5, color=ROSE_DEEP, lw=1.1, ls="--")
    ax_h.set_yticks(np.arange(len(ba_order)), ba_order, fontsize=5.5)
    ax_h.set_xticks([0, 6, 13, 17, 23], ["00", "06", "13", "17", "23"], fontsize=6.1)
    ax_h.set_xlabel("BA local standard hour", fontsize=6.6)
    for sp in ax_h.spines.values():
        sp.set_color(SLATE)
        sp.set_linewidth(0.55)

    cb_s5 = fig.add_axes([0.115, 0.910, 0.250, 0.009])
    cbs = fig.colorbar(im, cax=cb_s5, orientation="horizontal")
    cb_s5.text(
        1.09, 0.5, r"lb / $\mathrm{MWh}_{\rm net}$", transform=cb_s5.transAxes, va="center", fontsize=6.9
    )
    cbs.set_ticks([t for t in [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5] if norm_z.vmin <= t <= norm_z.vmax])
    cbs.outline.set_linewidth(0.4)
    cbs.ax.tick_params(labelsize=5.0, length=1.8, pad=1)

    yb_ba = np.arange(len(ba_order))
    ax_r.axvline(0.0, color=CHARCOAL, lw=0.7, ls=":")
    bar_cols = [ROSE if v >= 0 else FJORD for v in aft_meds]
    ax_r.barh(yb_ba, aft_meds, height=0.68, color=bar_cols, edgecolor=CHARCOAL, lw=0.5)
    ax_r.invert_yaxis()
    ax_r.set_ylim(len(ba_order) - 0.5, -0.5)
    ax_r.set_yticks([])
    ax_r.set_xlabel("13–18 LST median\n" + r"(lb / $\mathrm{MWh_{net}}$, signed)", fontsize=5.9)

    panel_header(fig, 0.03, 0.365, "b", "Afternoon replacement rates")
    ax_b1 = fig.add_axes([0.215, 0.068, 0.340, 0.238])
    ax_b2 = fig.add_axes([0.615, 0.068, 0.340, 0.238])
    style_axis(ax_b1, grid="x")
    style_axis(ax_b2, grid="x")

    b_rows = [
        ("high_solar_curtailment", "High-solar curtailment (51 BAs)", FJORD_ICE),
        ("ba_ccgt_mean", "Covered CCGT mean (32 BAs)", FJORD_MID),
        ("ba_cems_marginal", "BA fossil marginal (51 BAs)", FJORD),
        ("ba_peaker_non_ccgt", "Non-CCGT peaker (47 BAs)", ROSE),
    ]
    key = [
        Line2D([], [], ls="", marker="o", mfc=WHITE, mec=CHARCOAL, markersize=4, label="Median"),
        Line2D([], [], color=FJORD, lw=2.3, label="IQR"),
        Line2D([], [], color=CHARCOAL, lw=0.8, label="95% interval"),
    ]
    fig.legend(handles=key, loc="center", bbox_to_anchor=(0.72, 0.337), ncol=3, frameon=False, fontsize=6.3)
    aft_all = ba_df[ba_df["local_hour"].between(13, 17)]
    ax_b1.axvline(0.0, color=CHARCOAL, lw=0.75, ls="--")
    ax_b2.axvline(0.0, color=CHARCOAL, lw=0.75, ls="--")
    for ri, (rk, _, col_r) in enumerate(b_rows):
        sr = (
            aft_all[aft_all["row_type"] == rk]
            .groupby("ba", as_index=False)[["co2_t_per_mwh", "nox_lb_per_mwh"]]
            .median()
        )
        c_v = sr["co2_t_per_mwh"].dropna().to_numpy()
        n_v = sr["nox_lb_per_mwh"].dropna().to_numpy()
        draw_halfeye_horizontal(
            ax_b1, c_v, y_base=float(ri), height=0.55, color=col_r, clip_lower=0.0 if c_v.min() >= 0.0 else None
        )
        draw_halfeye_horizontal(
            ax_b2, n_v, y_base=float(ri), height=0.55, color=col_r, clip_lower=0.0 if n_v.min() >= 0.0 else None
        )

    ax_b1.set_yticks(np.arange(len(b_rows)) + 0.12, [b[1] for b in b_rows], fontsize=6.0)
    ax_b2.set_yticks(np.arange(len(b_rows)) + 0.12, [])
    ax_b1.set_ylim(-0.3, 3.85)
    ax_b2.set_ylim(-0.3, 3.85)
    ax_b1.set_xlabel(r"Afternoon marginal $\mathrm{CO_2}$ (t / $\mathrm{MWh_{net}}$)", fontsize=6.5)
    ax_b2.set_xlabel(r"Afternoon marginal $\mathrm{NO_x}$ (lb / $\mathrm{MWh_{net}}$, signed)", fontsize=6.5)

    return save_figure(fig, fig_dir / "figS5_ba_marginal_emissions_atlas")


def figS6(data_dir: Path, fig_dir: Path) -> list[Path]:
    """Decompose excess system emissions and show open-loop own-oracle regret."""
    replay = load_table(
        data_dir,
        "figS6_milp_cross_oracle_regret",
        columns=["optimizer", "scoring_model", "policy", "replay_regret", STACK, GRID, NET],
    )
    own = replay[replay.scoring_model.eq("EquivGrey-Net")]
    emissions = own[own.policy.eq("min_afternoon_nox")].groupby("optimizer")[[STACK, GRID, NET]].mean()
    baseline = emissions.loc["EquivGrey-Net Epigraph MILP"]
    excess = emissions.subtract(baseline).sort_values(NET, kind="stable")
    fig = create_figure(width=8.0, height=6.49)
    panel_header(fig, 0.03, 0.973, "a", "Excess afternoon emissions")
    ax = fig.add_axes([0.236, 0.542, 0.478, 0.340])
    style_axis(ax, grid="x")
    y = np.arange(len(excess))
    ax.barh(y, excess[STACK], height=0.47, color=FJORD_MID, lw=0)
    ax.barh(y, excess[GRID], left=excess[STACK], height=0.47, color=OCHRE, lw=0)
    ax.scatter(excess[NET], y, s=14, color=FJORD_DEEP, zorder=4)
    names = [opt.replace("ConfigGraph-Spline", "ConfigGraph-Spline MILP") for opt in excess.index]
    ax.set_yticks(y, names, fontsize=7)
    ax.set_ylim(len(y) - 0.45, -0.55)
    ax.set_xlim(-0.6, 27)
    ax.set_xlabel(f"Excess above {baseline[NET]:.1f} lb/window optimum (lb/window)", fontsize=7.5)
    for x, column, label in [(1.12, STACK, "Stack"), (1.31, GRID, "Grid"), (1.50, NET, "Net")]:
        ax.text(x, 1.02, label, transform=ax.transAxes, ha="right", weight="bold", fontsize=7)
        for row, value in enumerate(excess[column]):
            ax.text(
                x,
                row,
                f"{value:+.2f}".replace("-", "−"),
                transform=ax.get_yaxis_transform(),
                va="center",
                ha="right",
                color=FJORD_DEEP if column == NET else CHARCOAL,
                fontsize=7,
            )
    ax.legend(
        handles=[
            Patch(color=FJORD_MID, label="Stack"),
            Patch(color=OCHRE, label="Grid"),
            Line2D([], [], color=FJORD_DEEP, marker="o", ls="", markersize=4, label="Net"),
        ],
        ncol=3,
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        fontsize=7,
    )

    panel_header(fig, 0.03, 0.433, "b", "Open-loop proxy regret")
    priced = fig.add_axes([0.142, 0.210, 0.783, 0.162])
    minimum = fig.add_axes([0.142, 0.072, 0.783, 0.043])
    proxy = own[own.optimizer.eq("EquivGrey-Net GCM-Proxy LP")].groupby("policy").replay_regret
    policies = [
        "Fuel-Min",
        "$2,500/ton",
        "$5,000/ton",
        "$10,000/ton",
        "$15,000/ton",
        "$25,000/ton",
        "$40,000/ton",
    ]
    for axis, keys, labels, unit, color in [
        (priced, policies, ["0", "2,500", "5,000", "10,000", "15,000", "25,000", "40,000"], "USD", FJORD),
        (minimum, ["min_afternoon_nox"], [r"Min $\mathrm{NO_x}$"], "lb", ROSE_DEEP),
    ]:
        style_axis(axis, grid="x")
        for i, key in enumerate(keys):
            values = proxy.get_group(key)
            mean, p95 = values.mean(), values.quantile(0.95)
            axis.hlines(i, mean, p95, color=tint(color, 0.55), lw=1.1)
            axis.plot(mean, i, "o", color=color, ms=4)
            axis.plot(p95, i, "o", mec=color, mfc=WHITE, ms=4)
            for x, offset, align in [(mean, -6, "right"), (p95, 6, "left")]:
                number = f"{x:,.0f}" if unit == "USD" else f"{x:.2f}"
                axis.annotate(
                    number,
                    (x, i),
                    xytext=(offset, 0),
                    textcoords="offset points",
                    va="center",
                    ha=align,
                    fontsize=6.7,
                    color=color,
                )
        axis.set_xlim(0, 1650 if unit == "USD" else 2.4)
        axis.set_ylim(len(keys) - 0.5, -0.5)
        axis.set_yticks(range(len(keys)), labels, fontsize=7)
        axis.set_xlabel(f"GCM-Proxy LP regret ({unit}/window)", fontsize=7.3)
    priced.set_ylabel(r"$\mathrm{NO_x}$ price (USD/short ton)", fontsize=7.1)
    key = [
        Line2D([], [], ls="", marker="o", markersize=4, mec=FJORD, mfc=fill, label=label)
        for fill, label in [(FJORD, "Mean"), (WHITE, "95th percentile")]
    ]
    priced.legend(handles=key, frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1.00), fontsize=7)
    return save_figure(fig, fig_dir / "figS6_cross_oracle_milp_regret")
