"""Graphical abstract and supplementary figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

from ..io import load_table, matched_forecasts
from .style import (
    CHARCOAL,
    CMAP_FJORD_ROSE,
    FJORD,
    FJORD_DEEP,
    FJORD_ICE,
    FJORD_MID,
    FJORD_TINT,
    MUTE,
    OCHRE,
    OCHRE_DEEP,
    ROSE,
    ROSE_DEEP,
    ROSE_MID,
    ROSE_TINT,
    RULE,
    SLATE,
    WHITE,
    apply_figure_style,
    create_figure,
    draw_halfeye_horizontal,
    draw_manifold_glyph,
    make_zero_norm,
    panel_header,
    save_figure,
    style_axis,
    tint,
)


def graphical_abstract(data_dir: Path, fig_dir: Path) -> list[Path]:
    """Summarize restart timing, steam-header configurations and dispatch outcomes."""
    apply_figure_style()
    sol_df = load_table(data_dir, "fig1_solar_regime_migration")
    diu_df = load_table(data_dir, "fig1_diurnal_synchronization")
    dual_df = load_table(data_dir, "fig2_dualblock_consolidation")
    par_f = load_table(data_dir, "fig6_same_service_pareto_milp")

    fig = plt.figure(figsize=(8.80, 3.55), facecolor=WHITE)
    bg_ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=WHITE)
    bg_ax.set_xlim(0, 100)
    bg_ax.set_ylim(0, 40)
    bg_ax.set_axis_off()

    for vx in (32.2, 65.4):
        bg_ax.plot([vx, vx], [2.8, 37.6], color=RULE, lw=1.0)

    headers = [
        (2.0, "1. Sunrise Trough \u2192 Afternoon Restart Clock"),
        (34.0, "2. Steam-Header Symmetry & EquivGrey-Net"),
        (67.2, "3. Stack-vs-Grid Waterfall & Flexibility Divide"),
    ]
    for hx, htxt in headers:
        bg_ax.text(hx, 38.2, htxt, fontsize=8.1, fontweight="bold", color=CHARCOAL, va="top")

    # Morning entries and afternoon restarts
    ax1 = fig.add_axes([0.036, 0.155, 0.262, 0.655])
    style_axis(ax1, grid="none")
    hr_s4 = sol_df[(sol_df["row_type"] == "hourly") & (sol_df["solar_regime"] == "S4_ge25pct")].sort_values(
        "hour_lst"
    )
    hrs = hr_s4["hour_lst"].to_numpy()
    ent = hr_s4["entry_clock_share"].to_numpy()
    rst = hr_s4["gt_reignitions_per_active_day"].to_numpy()
    ent_n = ent / max(ent.max(), 1e-6)
    rst_n = rst / max(rst.max(), 1e-6)

    qh = diu_df[diu_df["row_type"] == "quarterly_hourly"]
    m_sub = qh[qh["entry_period"] == "morning_06_12"]
    aft_sh = (
        100.0 * float(m_sub["afternoon_gt_reignitions"].sum()) / max(float(m_sub["gt_reignitions"].sum()), 1.0)
    )

    ax1.axvspan(6, 12.99, facecolor=FJORD_TINT, alpha=0.88, zorder=0)
    ax1.axvspan(13, 18, facecolor=ROSE_TINT, alpha=0.95, zorder=0)
    ax1.fill_between(hrs, 0, ent_n, facecolor=tint(FJORD, 0.36), edgecolor=FJORD, lw=1.6)
    ax1.fill_between(hrs, 0, rst_n, facecolor=tint(ROSE, 0.44), edgecolor=ROSE_DEEP, lw=1.6)
    ax1.text(
        8.2,
        1.05,
        "06–13 LST\nsunrise entry",
        ha="center",
        va="bottom",
        fontsize=5.9,
        fontweight="bold",
        color=FJORD_DEEP,
    )
    ax1.text(
        16.0,
        1.05,
        f"13–18 LST\n{aft_sh:.1f}% restarts",
        ha="center",
        va="bottom",
        fontsize=5.9,
        fontweight="bold",
        color=ROSE_DEEP,
    )
    ax1.set_xlim(0, 23)
    ax1.set_ylim(0, 1.36)
    ax1.set_yticks([])
    ax1.set_xticks([0, 6, 12, 18, 23], ["00", "06", "12", "18", "23"], fontsize=6.4)
    ax1.set_xlabel("Plant local standard time (h)", fontsize=6.8)

    # Single- and dual-header configurations
    bal_s = dual_df[
        (dual_df["row_type"] == "plant_paired")
        & (dual_df["interior_dwell_h"] == 4.0)
        & (dual_df["support"] == "all_three_orientations")
        & (dual_df["mode"] == "hardware_balanced_half_sum")
    ]["split_minus_mode_heat_rate_mmbtu_per_mwh"].dropna()
    if bal_s.empty:
        raise RuntimeError(
            "Missing 4-h plant_paired hardware_balanced_half_sum rows in fig2_dualblock_consolidation.csv"
        )
    hr_div = float(bal_s.mean())

    ax2 = fig.add_axes([0.338, 0.115, 0.300, 0.725])
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.set_axis_off()
    ax2.plot([0.2, 9.8], [5.0, 5.0], color=RULE, lw=0.8)

    draw_manifold_glyph(ax2, 1.80, 7.55, [(2, 2), (0, 2)], w=2.65, h=3.1, active_color=FJORD)
    ax2.text(
        3.48,
        7.55,
        "Dual 2\u00d7(2\u00d71) + EquivGrey-Net\n"
        f"2+0 saves +{hr_div:.3f} MMBtu/MWh\n"
        r"#1 rolling unseen $\mathrm{CO_2}$ & $\mathrm{NO_x}$",
        va="center",
        ha="left",
        fontsize=5.85,
        fontweight="bold",
        color=FJORD_DEEP,
    )

    draw_manifold_glyph(ax2, 1.80, 2.45, [(1, 2)], w=1.92, h=3.1, active_color=ROSE)
    ax2.text(
        3.48,
        2.45,
        "Single 2\u00d71 / 3\u00d71 Manifold\n" "Shared HRSG\u2192ST header:\n" "No 2+0 consolidation option",
        va="center",
        ha="left",
        fontsize=5.85,
        fontweight="bold",
        color=ROSE_DEEP,
    )

    # Stack emissions, grid offsets and zero-import dispatch
    ax3_top = fig.add_axes([0.715, 0.548, 0.258, 0.268])
    ax3_bot = fig.add_axes([0.715, 0.145, 0.258, 0.255])
    style_axis(ax3_top, grid="x")
    style_axis(ax3_bot, grid="x")

    na_m = (
        par_f[
            (par_f["regime_slice"] == "full_market_fleet")
            & (par_f["boundary"] == "ba_cems_marginal")
            & (par_f["period"] == "all_2025_2026q3")
            & (par_f["stratum"] == "May-Sep morning ozone nonattainment")
            & (par_f["topology_group"] == "all")
        ]
        .groupby("policy", as_index=False)[
            [
                "windows",
                "co2_ton",
                "stack_afternoon_nox_lb",
                "grid_replacement_afternoon_nox_lb",
                "net_system_afternoon_nox_lb",
            ]
        ]
        .sum()
        .set_index("policy")
    )
    n_win_na = int(na_m.loc["Fuel-Min", "windows"])
    d_stk_k = (
        float(na_m.loc["min_afternoon_nox", "stack_afternoon_nox_lb"])
        - float(na_m.loc["Fuel-Min", "stack_afternoon_nox_lb"])
    ) / 1000.0
    d_grd_k = (
        float(na_m.loc["min_afternoon_nox", "grid_replacement_afternoon_nox_lb"])
        - float(na_m.loc["Fuel-Min", "grid_replacement_afternoon_nox_lb"])
    ) / 1000.0
    d_net_k = (
        float(na_m.loc["min_afternoon_nox", "net_system_afternoon_nox_lb"])
        - float(na_m.loc["Fuel-Min", "net_system_afternoon_nox_lb"])
    ) / 1000.0
    pct_net = 100.0 * d_net_k * 1000.0 / max(float(na_m.loc["Fuel-Min", "net_system_afternoon_nox_lb"]), 1.0)
    pct_co2 = (
        100.0
        * (float(na_m.loc["min_afternoon_nox", "co2_ton"]) - float(na_m.loc["Fuel-Min", "co2_ton"]))
        / max(float(na_m.loc["Fuel-Min", "co2_ton"]), 1.0)
    )

    # The grid offset starts at the end of the stack contribution.
    ax3_top.axvline(0.0, color=CHARCOAL, lw=0.75, ls=":")
    ax3_top.barh(2, d_stk_k, left=0.0, height=0.52, facecolor=ROSE, edgecolor=CHARCOAL, lw=0.5)
    ax3_top.barh(1, d_grd_k, left=d_stk_k, height=0.52, facecolor=OCHRE, edgecolor=CHARCOAL, lw=0.5)
    ax3_top.barh(0, d_net_k, left=0.0, height=0.52, facecolor=CHARCOAL, edgecolor=CHARCOAL, lw=0.5)
    ax3_top.plot([d_stk_k, d_stk_k], [1.26, 1.74], color=SLATE, lw=0.65, ls="--")
    ax3_top.plot([d_net_k, d_net_k], [0.26, 0.74], color=SLATE, lw=0.65, ls="--")
    ax3_top.text(
        d_stk_k + 3.0,
        2,
        f"{d_stk_k:+.0f}k lb",
        va="center",
        ha="left",
        fontsize=5.1,
        fontweight="bold",
        color=WHITE,
    )
    ax3_top.text(
        d_stk_k + d_grd_k + 2.5,
        1,
        f"{d_grd_k:+.0f}k lb",
        va="center",
        ha="left",
        fontsize=4.95,
        fontweight="bold",
        color=OCHRE_DEEP,
    )
    ax3_top.text(
        d_net_k / 2.0,
        0,
        f"{d_net_k:+.0f}k ({pct_net:+.1f}%)",
        va="center",
        ha="center",
        fontsize=5.0,
        fontweight="bold",
        color=WHITE,
    )
    ax3_top.set_yticks([0, 1, 2], ["Net sys.", "BA grid", "Stack"], fontsize=5.6)
    ax3_top.set_xlim(min(d_stk_k * 1.12, -155.0), 18.0)
    ax3_top.set_title(
        rf"{n_win_na:,} nonattain. windows (Min-$\mathrm{{NO_x}}$ vs Fuel, {pct_co2:+.2f}% $\mathrm{{CO_2}}$)",
        fontsize=5.55,
        fontweight="bold",
        pad=2.0,
    )
    ax3_top.set_xlabel(r"Afternoon $\Delta\mathrm{NO_x}$ ($10^3$ lb, model-based)", fontsize=5.6)

    p_int_ga = (
        par_f[
            (par_f["regime_slice"] == "full_market_fleet")
            & (par_f["period"] == "all_2025_2026q3")
            & (par_f["stratum"] == "May-Sep morning ozone nonattainment")
            & (par_f["boundary"] == "same_plant_internal")
            & (par_f["policy"] == "min_afternoon_nox")
        ]
        .groupby("topology_group", as_index=False)[["windows", "changed_windows"]]
        .sum()
        .set_index("topology_group")
    )
    du_ga = (
        100.0
        * float(p_int_ga.loc["dual_block", "changed_windows"])
        / float(p_int_ga.loc["dual_block", "windows"])
    )
    sg_ga = (
        100.0
        * float(p_int_ga.loc["single_block", "changed_windows"])
        / float(p_int_ga.loc["single_block", "windows"])
    )

    ax3_bot.barh([1, 0], [du_ga, sg_ga], height=0.52, color=[FJORD, ROSE_MID], edgecolor=CHARCOAL, lw=0.55)
    ax3_bot.text(
        du_ga - 3.5, 1, f"{du_ga:.1f}%", va="center", ha="right", fontsize=6.2, fontweight="bold", color=WHITE
    )
    ax3_bot.text(
        sg_ga + 2.5, 0, f"{sg_ga:.1f}%", va="center", ha="left", fontsize=6.2, fontweight="bold", color=CHARCOAL
    )
    ax3_bot.set_yticks([0, 1], ["Single", "Dual"], fontsize=6.0)
    ax3_bot.set_xlim(0, 102)
    ax3_bot.set_title(
        rf"0-import Min-$\mathrm{{NO_x}}$ reshaping ({du_ga / sg_ga:.2f}×)", fontsize=5.55, fontweight="bold", pad=2.0
    )
    ax3_bot.set_xlabel("Shifted nonattainment windows (%)", fontsize=5.7)

    return save_figure(fig, fig_dir / "graphical_abstract", dpi=450)


def figS1(data_dir: Path, fig_dir: Path) -> list[Path]:
    """Plot empirical heat-rate distributions and load-knot sensitivity."""
    duct = load_table(data_dir, "fig2_duct_hinge_envelopes")
    dens = load_table(data_dir, "fig2_steady_bin_density")
    prof = load_table(data_dir, "figS1_duct_hinge_profile")

    fig = create_figure(
        "Empirical steady-state heat-rate density and 5-fold parent-disjoint knot identifiability",
        "Six multi-train blocks (2D empirical hour density + load-support rug) & 2022\u20132024 parent-CV knot profile",
        width=7.48,
        height=7.75,
    )

    blk_pairs = (
        duct[["block_key", "plant_code", "online_gt_count"]].drop_duplicates().head(6).to_dict("records")
    )
    letters = ["a", "b", "c", "d", "e", "f"]
    for idx, rec in enumerate(blk_pairs):
        r_i, c_i = divmod(idx, 3)
        x0 = 0.072 + c_i * 0.312
        y0 = 0.635 - r_i * 0.295
        bk = int(rec["block_key"])
        pc = int(rec["plant_code"])
        kg = int(rec["online_gt_count"])

        se = duct[(duct["block_key"] == bk) & (duct["online_gt_count"] == kg)]
        is_df = bool(se["duct_fired"].iloc[0]) if not se.empty and "duct_fired" in se.columns else False
        df_tag = "Duct-fired (95% anchor)" if is_df else "Unfired block"
        panel_header(
            fig, x0 - 0.036, y0 + 0.248, letters[idx], f"Plant {pc} ({kg} GT)", f"Block {bk} \u00b7 {df_tag}"
        )
        ax = fig.add_axes([x0, y0, 0.258, 0.195])
        style_axis(ax, grid="both")

        sd = dens[(dens["block_key"] == bk) & (dens["online_gt_count"] == kg)]
        max_h = max(sd["hours"].max(), 1) if not sd.empty else 1
        for _, rd in sd.iterrows():
            u0 = float(rd["load_fraction_bin"]) * 100.0
            u1 = float(rd["load_fraction_bin_upper"]) * 100.0
            h0 = float(rd["heat_rate_bin"])
            h1 = float(rd["heat_rate_bin_upper"])
            wa = float(np.clip(0.15 + 0.68 * np.sqrt(rd["hours"] / max_h), 0.15, 0.85))
            ax.add_patch(
                Rectangle((u0, h0), u1 - u0, h1 - h0, facecolor=tint(FJORD, wa), edgecolor="none", zorder=1)
            )

        if not sd.empty:
            uh = sd.groupby("load_fraction_bin", as_index=False)["hours"].sum()
            uh_max = max(float(uh["hours"].max()), 1.0)
            for _, ru in uh.iterrows():
                bh = 0.48 * float(ru["hours"]) / uh_max
                ax.add_patch(
                    Rectangle(
                        (float(ru["load_fraction_bin"]) * 100.0, 6.20),
                        2.0,
                        bh,
                        facecolor=FJORD_ICE,
                        edgecolor="none",
                        alpha=0.75,
                        zorder=2,
                    )
                )

        sp = se[se["curve"].str.contains("spline", case=False)].sort_values("unit_load_fraction")
        ln = se[se["curve"].str.contains("Linear", case=False)].sort_values("unit_load_fraction")
        if not sp.empty:
            us = sp["unit_load_fraction"].to_numpy() * 100.0
            hs = sp["heat_rate_mmbtu_per_mwh"].to_numpy()
            if is_df and pd.notna(sp["duct_hinge_load_fraction"].iloc[0]):
                hu = float(sp["duct_hinge_load_fraction"].iloc[0]) * 100.0
                ax.axvspan(hu, 114, facecolor=ROSE_TINT, alpha=0.82, zorder=0)
                ax.axvline(hu, color=ROSE, lw=0.95, ls=":")
            ax.plot(us, hs, color=FJORD, lw=1.75, label="Convex spline")
        if not ln.empty:
            ax.plot(
                ln["unit_load_fraction"] * 100.0,
                ln["heat_rate_mmbtu_per_mwh"],
                color=ROSE,
                lw=1.30,
                ls="--",
                label="Linear MSG-UC",
            )

        ax.set_xlim(38, 114)
        ax.set_ylim(6.2, 11.2)
        if r_i == 1:
            ax.set_xlabel("Load fraction (%)", fontsize=6.3)
        if c_i == 0:
            ax.set_ylabel("Heat rate (MMBtu/MWh)", fontsize=6.3)
        if idx == 0:
            ax.legend(
                frameon=False,
                fontsize=5.1,
                loc="lower center",
                bbox_to_anchor=(0.50, 1.01),
                ncol=2,
                columnspacing=0.6,
            )

    # Load-knot estimates across five validation folds
    panel_header(
        fig,
        0.036,
        0.258,
        "g",
        "5-fold parent-disjoint interior-knot & supplemental-firing sensitivity profile (2022\u20132024)",
        "Shaded fold-SE ribbon + centered fold dispersion around selected unfired knot (74%) & duct anchor (95%)",
    )
    ax_g1 = fig.add_axes([0.088, 0.062, 0.385, 0.138])
    ax_g2 = fig.add_axes([0.565, 0.062, 0.392, 0.138])
    style_axis(ax_g1, grid="both")
    style_axis(ax_g2, grid="both")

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
        xk_p, yk_m - yk_se, yk_m + yk_se, facecolor=tint(FJORD, 0.16), edgecolor="none", label="\u00b11 SE"
    )
    ax_g1.fill_between(
        xk_p, yk_m - 0.5 * yk_se, yk_m + 0.5 * yk_se, facecolor=tint(FJORD, 0.34), edgecolor="none"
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
    )
    ax_g1.set_xlabel("Unfired interior knot (% capacity)", fontsize=6.4)
    ax_g1.set_ylabel(r"CV Heat MSE ($\times 10^{-3}$/MW)", fontsize=6.2)
    ax_g1.legend(frameon=False, fontsize=5.1, loc="upper right")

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
    ax_g2.fill_between(xu_p, yu_m - yu_se, yu_m + yu_se, facecolor=tint(ROSE, 0.16), edgecolor="none")
    ax_g2.fill_between(
        xu_p, yu_m - 0.5 * yu_se, yu_m + 0.5 * yu_se, facecolor=tint(ROSE, 0.34), edgecolor="none"
    )
    ax_g2.plot(xu_p, yu_m, color=ROSE_DEEP, lw=2.0)
    ax_g2.axvline(95.0, color=OCHRE_DEEP, lw=0.95, ls="--")
    i95 = np.where(np.isclose(xu_p, 95.0))[0]
    if len(i95):
        ax_g2.scatter(
            [95.0], [float(yu_m[i95[0]])], s=34, facecolor=OCHRE, edgecolor=CHARCOAL, lw=0.7, zorder=5
        )
    ax_g2.set_xlabel("Supplemental-firing anchor $u_{\\mathrm{duct}}$ (%)", fontsize=6.4)
    ax_g2.set_ylabel(r"CV Heat MSE ($\times 10^{-3}$/MW)", fontsize=6.2)

    return save_figure(fig, fig_dir / "figS1_duct_hinge_six_blocks")


def figS2(data_dir: Path, fig_dir: Path) -> list[Path]:
    """Track afternoon restart timing across nineteen quarters."""
    diu = load_table(data_dir, "fig1_diurnal_synchronization")
    qh = diu[diu["row_type"] == "quarterly_hourly"].copy()

    fig = create_figure(
        "Quarterly afternoon restart synchronization across all 19 quarters (2022Q1\u20132026Q3)",
        "Median, IQR & p10\u2013p90 diurnal GT restart envelopes across entry/ozone strata & 19-quarter [13:00, 18:00) differential",
        width=7.48,
        height=6.95,
    )

    strata = [
        ("morning_06_12", "nonattainment", "a", "Morning (06\u201312) \u00b7 Ozone Nonattainment", ROSE_DEEP),
        (
            "morning_06_12",
            "attainment_or_maintenance",
            "b",
            "Morning (06\u201312) \u00b7 Attainment / Maintenance",
            ROSE,
        ),
        ("overnight_22_05", "nonattainment", "c", "Overnight (22\u201305) \u00b7 Ozone Nonattainment", FJORD),
        (
            "overnight_22_05",
            "attainment_or_maintenance",
            "d",
            "Overnight (22\u201305) \u00b7 Attainment / Maintenance",
            FJORD_MID,
        ),
    ]
    quarters = sorted(qh["quarter"].dropna().unique())

    for si, (ew, oz_k, let_s, ttl_s, col_s) in enumerate(strata):
        r_i, c_i = divmod(si, 2)
        x0 = 0.082 + c_i * 0.472
        y0 = 0.650 - r_i * 0.278
        panel_header(
            fig, x0 - 0.048, y0 + 0.236, let_s, ttl_s, "19-quarter median, IQR & p10\u2013p90 envelope"
        )
        ax = fig.add_axes([x0, y0, 0.398, 0.178])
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

    panel_header(
        fig,
        0.034,
        0.285,
        "e",
        "Morning minus overnight [13:00, 18:00) restart-share differential across 19 quarters",
        "Positive values in every quarter confirm persistent solar-timed afternoon synchronization",
    )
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
    ax_e.set_ylabel("Morning \u2212 Overnight (pp)", fontsize=6.6)
    ax_e.set_ylim(0, 74)
    ax_e.legend(frameon=False, fontsize=5.8, loc="upper left", ncol=2)

    return save_figure(fig, fig_dir / "figS2_quarterly_synchronization_19q")


def figS3(data_dir: Path, fig_dir: Path) -> list[Path]:
    """Compare donor support and model errors for unseen operators."""
    donor = load_table(data_dir, "fig5_donor_support_shrinkage")
    abl = matched_forecasts(load_table(data_dir, "fig5_ablation_and_conformal"))

    fig = create_figure(
        "Unseen hardware donor-parent shrinkage and eight-predictor architecture comparison",
        "Out-of-operator unseen block donor support & hourly RMSE across all 8 evaluated predictors (2025 unseen)",
        width=7.48,
        height=7.15,
    )

    panel_header(
        fig,
        0.030,
        0.892,
        "a",
        "Unseen block donor-parent census & parent-balanced shrinkage weight",
        "107 unseen block-year evaluations shrunk monotonically by distinct historical donor-parent support $m/(m+24)$",
    )
    ax_a1 = fig.add_axes([0.088, 0.548, 0.375, 0.282])
    ax_a2 = fig.add_axes([0.558, 0.548, 0.398, 0.282])
    style_axis(ax_a1, grid="y")
    style_axis(ax_a2, grid="both")

    donor["sup_bin"] = pd.cut(
        donor["n_donor_parents"],
        bins=[-1, 0, 1, 3, 999],
        labels=["0 parents", "1 parent", "2\u20133 parents", "4+ parents"],
    )
    b_ord = ["0 parents", "1 parent", "2\u20133 parents", "4+ parents"]
    cnts = [int((donor["sup_bin"] == b).sum()) for b in b_ord]
    xb = np.arange(len(b_ord))
    bars = ax_a1.bar(
        xb, cnts, width=0.56, color=[ROSE, ROSE_MID, FJORD_MID, FJORD_DEEP], edgecolor=CHARCOAL, lw=0.65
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
    ax_a2.fill_between(
        m_grid, 0, 100.0 * m_grid / (m_grid + 24.0), facecolor=tint(FJORD, 0.16), edgecolor="none"
    )
    ax_a2.plot(
        m_grid, 100.0 * m_grid / (m_grid + 24.0), color=FJORD_DEEP, lw=1.95, label=r"Parent-balanced $m/(m+24)$"
    )
    sc_pts = donor.drop_duplicates(["hardware_cell_id", "n_donor_parents", "dependent_hardware_weight"])
    ax_a2.scatter(
        sc_pts["n_donor_parents"],
        sc_pts["dependent_hardware_weight"] * 100.0,
        s=28,
        facecolor=OCHRE,
        edgecolor=CHARCOAL,
        lw=0.6,
        zorder=5,
        label="Evaluated cells",
    )
    ax_a2.set_xlabel("Distinct historical donor parents $m$", fontsize=7.0)
    ax_a2.set_ylabel("Dependent hardware weight (%)", fontsize=7.0)
    ax_a2.set_ylim(-1.5, max(float(donor["dependent_hardware_weight"].max() * 100.0) * 1.25, 38.0))
    ax_a2.legend(
        frameon=True, facecolor=WHITE, framealpha=0.90, edgecolor="none", fontsize=5.9, loc="upper left"
    )

    panel_header(
        fig,
        0.030,
        0.448,
        "b",
        "Architecture comparison & physics baseline ladder vs Holding+Cooling (A0)",
        "2025 unseen rolling 30-day & matched zero-shot hourly RMSE across all 8 evaluated predictors",
    )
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
    ax_b1.set_xlabel(r"Hourly $\mathrm{CO_2}$ RMSE (t / h)", fontsize=6.7)
    ax_b2.set_xlabel(r"Hourly $\mathrm{NO_x}$ RMSE (lb / h)", fontsize=6.7)
    ax_b1.legend(
        frameon=True, facecolor=WHITE, framealpha=0.90, edgecolor="none", fontsize=5.5, loc="upper right"
    )

    return save_figure(fig, fig_dir / "figS3_hardware_support_and_ablation")


def figS4(data_dir: Path, fig_dir: Path) -> list[Path]:
    """Compare hourly forecast errors against ConfigGraph-Spline."""
    fb = matched_forecasts(load_table(data_dir, "fig5_prospective_benchmark"))
    sub_ct = fb[fb["scope"] == "Complete trajectories"].copy()

    fig = create_figure(
        "Seven-model out-of-time and unseen-operator benchmark relative to ConfigGraph-Spline",
        "Signed % hourly RMSE difference vs ConfigGraph-Spline (left of 0 = lower error than Spline; right margin lists EquivGrey-Net vs Spline)",
        width=7.48,
        height=7.45,
    )

    cohorts_rows = [
        ("2025 seen", "all", "frozen", "2025 Seen (Frozen)"),
        ("2026Q1–Q3 seen", "all", "frozen", "2026 Seen (Frozen)"),
        ("2025 unseen", "all", "zero_shot", "2025 Unseen \u00b7 ZS"),
        ("2025 unseen", "all", "rolling_30_day", "2025 Unseen \u00b7 Roll 30-d"),
        ("2025 unseen", "may_sep", "rolling_30_day", "2025 May\u2013Sep \u00b7 Roll 30-d"),
        ("2026Q1–Q3 unseen", "all", "zero_shot", "2026 Unseen \u00b7 ZS"),
        ("2026Q1–Q3 unseen", "all", "rolling_30_day", "2026 Unseen \u00b7 Roll 30-d"),
        ("2026Q1–Q3 unseen", "may_sep", "rolling_30_day", "2026 May\u2013Sep \u00b7 Roll 30-d"),
    ]
    comp_models = [
        ("equiv_grey_net", "EquivGrey-Net", FJORD_DEEP, -0.30),
        ("local_grey_box", "Local Grey-Box", FJORD_MID, -0.18),
        ("catboost", "CatBoost", OCHRE, -0.06),
        ("static_plant", "Static Plant", SLATE, +0.06),
        ("iso_msg_uc", "ISO MSG-UC", ROSE, +0.18),
        ("wwsis_2", "WWSIS-2", ROSE_DEEP, +0.30),
    ]

    for pi, (col_m, let_p, ttl_p, y_hdr, rect_p, unit_s) in enumerate(
        [
            (
                "hour_rmse_co2_metric_ton",
                "a",
                r"Hourly $\mathrm{CO_2}$ RMSE % difference relative to ConfigGraph-Spline",
                0.896,
                [0.235, 0.518, 0.610, 0.308],
                "t/h",
            ),
            (
                "hour_rmse_nox_lb",
                "b",
                r"Hourly $\mathrm{NO_x}$ RMSE % difference relative to ConfigGraph-Spline",
                0.456,
                [0.235, 0.072, 0.610, 0.312],
                "lb/h",
            ),
        ]
    ):
        panel_header(
            fig,
            0.030,
            y_hdr,
            let_p,
            ttl_p,
            "All 6 non-Spline models across 8 key cohorts (symlog axis; 2-decimal margin)",
        )
        ax = fig.add_axes(rect_p)
        style_axis(ax, grid="x")
        ax.set_xscale("symlog", linthresh=25.0, linscale=1.0)
        ax.axvline(0.0, color=CHARCOAL, lw=0.95, zorder=3)
        ax.axvspan(-45, 0, facecolor=FJORD_TINT, alpha=0.45, zorder=0)

        yr = np.arange(len(cohorts_rows))[::-1]
        for yi, (ck, sk, ak, _) in zip(yr, cohorts_rows):
            sr = sub_ct[
                (sub_ct["cohort"] == ck) & (sub_ct["season_filter"] == sk) & (sub_ct["adaptation_mode"] == ak)
            ]
            sp_r = sr[sr["model_name"] == "config_graph_spline"]
            if sp_r.empty:
                continue
            v_sp = float(sp_r[col_m].iloc[0])
            eq_r = sr[sr["model_name"] == "equiv_grey_net"]
            v_eq = float(eq_r[col_m].iloc[0]) if not eq_r.empty else np.nan
            for mk, _, col_b, dy in comp_models:
                rm = sr[sr["model_name"] == mk]
                if not rm.empty:
                    vm = float(rm[col_m].iloc[0])
                    pct = float(100.0 * (vm - v_sp) / max(v_sp, 1e-6))
                    ax.barh(yi + dy, pct, height=0.11, facecolor=col_b, edgecolor=CHARCOAL, lw=0.35, zorder=4)
            if np.isfinite(v_eq):
                ax.text(
                    285.0,
                    yi,
                    f"{v_eq:.2f} vs {v_sp:.2f}",
                    va="center",
                    ha="left",
                    fontsize=5.1,
                    fontweight="bold" if v_eq < v_sp else "normal",
                    color=FJORD_DEEP if v_eq < v_sp else ROSE_DEEP,
                    clip_on=False,
                )

        ax.set_yticks(yr, [r[3] for r in cohorts_rows], fontsize=5.8)
        ax.set_xlim(-38, 250)
        ax.set_xticks(
            [-30, -15, 0, 15, 30, 80, 180], ["-30", "-15", "0", "15", "30", "80", "180"], fontsize=5.5
        )
        ax.set_xlabel(f"% difference vs ConfigGraph-Spline ({unit_s}; negative = lower RMSE)", fontsize=6.3)
        if pi == 0:
            leg_handles = [
                Patch(facecolor=col_b, edgecolor=CHARCOAL, lw=0.35, label=mlbl)
                for _, mlbl, col_b, _ in comp_models
            ]
            ax.legend(
                handles=leg_handles,
                frameon=False,
                fontsize=5.0,
                loc="lower right",
                bbox_to_anchor=(1.02, 1.01),
                ncol=6,
                columnspacing=0.55,
                handlelength=1.0,
            )

    return save_figure(fig, fig_dir / "figS4_full_benchmark_dot_matrix")


def figS5(data_dir: Path, fig_dir: Path) -> list[Path]:
    """Show balancing-authority marginal emissions by hour and region."""
    ba_df = load_table(data_dir, "figS5_ba_marginal_emissions_atlas")

    fig = create_figure(
        "Signed balancing-authority marginal emissions atlas and boundary distributions",
        r"51 BAs & 2,448 marginal cells (104.29M CEMS records; zero-centered scale preserving all 113 negative $\mathrm{NO_x}$ slopes)",
        width=7.48,
        height=7.45,
    )

    panel_header(
        fig,
        0.030,
        0.896,
        "a",
        r"Warm-season BA marginal fossil $\mathrm{NO_x}$ intensity across 24 local hours",
        "Zero-centered diverging colormap (Blue < 0 marks negative marginal slopes; Rose > 0; dots mark negative cells)",
    )
    ax_h = fig.add_axes([0.115, 0.440, 0.610, 0.382])
    ax_r = fig.add_axes([0.742, 0.440, 0.212, 0.382])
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
    neg_y, neg_x = np.where(mat_ba < 0.0)
    if len(neg_x) > 0:
        ax_h.scatter(neg_x, neg_y, s=8, marker="o", facecolor=FJORD_DEEP, edgecolor=WHITE, lw=0.35, zorder=5)
    ax_h.axvline(12.5, color=ROSE_DEEP, lw=1.1, ls="--")
    ax_h.axvline(17.5, color=ROSE_DEEP, lw=1.1, ls="--")
    ax_h.set_yticks(np.arange(len(ba_order)), ba_order, fontsize=5.5)
    ax_h.set_xticks([0, 6, 12, 13, 17, 23], ["00", "06", "12", "13", "17", "23"], fontsize=6.1)
    ax_h.set_xlabel("BA local standard hour", fontsize=6.6)
    for sp in ax_h.spines.values():
        sp.set_color(SLATE)
        sp.set_linewidth(0.55)

    cb_s5 = fig.add_axes([0.115, 0.848, 0.250, 0.009])
    cbs = fig.colorbar(im, cax=cb_s5, orientation="horizontal")
    cbs.set_ticks([t for t in [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5] if norm_z.vmin <= t <= norm_z.vmax])
    cbs.outline.set_linewidth(0.4)
    cbs.ax.tick_params(labelsize=5.0, length=1.8, pad=1)

    yb_ba = np.arange(len(ba_order))
    ax_r.axvline(0.0, color=CHARCOAL, lw=0.7, ls=":")
    bar_cols = [ROSE if v >= 0 else FJORD for v in aft_meds]
    ax_r.barh(yb_ba, aft_meds, height=0.68, color=bar_cols, edgecolor=CHARCOAL, lw=0.35)
    ax_r.invert_yaxis()
    ax_r.set_ylim(len(ba_order) - 0.5, -0.5)
    ax_r.set_yticks([])
    ax_r.set_xlabel("13–18 LST median\n" + r"(lb / $\mathrm{MWh_{net}}$, signed)", fontsize=5.9)

    panel_header(
        fig,
        0.030,
        0.365,
        "b",
        "Signed afternoon [13:00, 18:00) replacement rates across all 51 BAs",
        "Complete signed distributions retaining negative marginal slopes down to minimum cell values",
    )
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
        draw_halfeye_horizontal(ax_b1, c_v, y_base=float(ri), height=0.55, color=col_r)
        draw_halfeye_horizontal(ax_b2, n_v, y_base=float(ri), height=0.55, color=col_r)

    ax_b1.set_yticks(np.arange(len(b_rows)) + 0.12, [b[1] for b in b_rows], fontsize=6.0)
    ax_b2.set_yticks(np.arange(len(b_rows)) + 0.12, [])
    ax_b1.set_ylim(-0.3, 3.85)
    ax_b2.set_ylim(-0.3, 3.85)
    ax_b1.set_xlabel(r"Afternoon marginal $\mathrm{CO_2}$ (t / $\mathrm{MWh_{net}}$)", fontsize=6.5)
    ax_b2.set_xlabel(r"Afternoon marginal $\mathrm{NO_x}$ (lb / $\mathrm{MWh_{net}}$, signed)", fontsize=6.5)

    return save_figure(fig, fig_dir / "figS5_ba_marginal_emissions_atlas")


def figS6(data_dir: Path, fig_dir: Path) -> list[Path]:
    """Compare replay regret across eight optimizers and four scoring models."""
    use_cols = [
        "window",
        "policy",
        "optimizer",
        "scoring_model",
        "replay_regret",
        "stack_afternoon_nox_lb",
        "grid_replacement_afternoon_nox_lb",
        "net_system_afternoon_nox_lb",
        "max_service_residual_mwh",
    ]
    s6 = load_table(data_dir, "figS6_milp_cross_oracle_regret", columns=use_cols)

    fig = create_figure(
        "Shared-menu cross-oracle replay regret and GCM-proxy versus trajectory-replay decomposition",
        "2,537 strict windows \u00d7 8 optimizer labels \u00d7 4 scoring oracles (Epigraph MILP shares exact trajectory selection on menu)",
        width=7.48,
        height=7.35,
    )

    panel_header(
        fig,
        0.030,
        0.894,
        "a",
        "Mean cross-oracle replay regret across 2,537 strict windows",
        r"Left: USD 5,000/short ton priced regret (USD/window)  $\cdot$  Right: Minimum afternoon $\mathrm{NO_x}$ regret (lb/window)",
    )
    ax_a1 = fig.add_axes([0.112, 0.535, 0.378, 0.295])
    ax_a2 = fig.add_axes([0.568, 0.535, 0.392, 0.295])
    style_axis(ax_a1, grid="y")
    style_axis(ax_a2, grid="y")

    oracles = ["EquivGrey-Net", "ConfigGraph-Spline", "ISO MSG-UC", "CatBoost"]
    orc_short = ["EquivNet\noracle", "CG-Spline\noracle", "MSG-UC\noracle", "CatBoost\noracle"]
    opts = [
        ("EquivGrey-Net Epigraph MILP", "EquivNet Epigraph/Replay*", FJORD_DEEP, -0.30),
        ("EquivGrey-Net GCM-Proxy LP", "EquivNet GCM-Proxy LP", FJORD_MID, -0.15),
        ("ConfigGraph-Spline", "CG-Spline MILP", OCHRE, 0.00),
        ("Matched-Menu CatBoost", "Matched CatBoost", ROSE, +0.15),
        ("ISO MSG-UC", "ISO MSG-UC", SLATE, +0.30),
    ]
    xo = np.arange(len(oracles))
    s_5k = (
        s6[s6["policy"] == "$5,000/ton"]
        .groupby(["optimizer", "scoring_model"], as_index=False)["replay_regret"]
        .mean()
    )
    s_mn = (
        s6[s6["policy"] == "min_afternoon_nox"]
        .groupby(["optimizer", "scoring_model"], as_index=False)["replay_regret"]
        .mean()
    )

    for opt_k, opt_lbl, col_o, off in opts:
        vals_5k, vm = [], []
        for orc in oracles:
            r5 = s_5k[(s_5k["optimizer"] == opt_k) & (s_5k["scoring_model"] == orc)]
            rm = s_mn[(s_mn["optimizer"] == opt_k) & (s_mn["scoring_model"] == orc)]
            vals_5k.append(float(r5["replay_regret"].iloc[0]) if not r5.empty else 0.0)
            vm.append(float(rm["replay_regret"].iloc[0]) if not rm.empty else 0.0)
        ax_a1.bar(xo + off, vals_5k, width=0.135, facecolor=col_o, edgecolor=CHARCOAL, lw=0.45, label=opt_lbl)
        ax_a2.bar(xo + off, vm, width=0.135, facecolor=col_o, edgecolor=CHARCOAL, lw=0.45, label=opt_lbl)

    ax_a1.set_xticks(xo, orc_short, fontsize=5.8)
    ax_a2.set_xticks(xo, orc_short, fontsize=5.8)
    ax_a1.set_ylabel("Mean regret at USD 5k/sh.t (USD/win.)", fontsize=6.2)
    ax_a2.set_ylabel(r"Mean Min-$\mathrm{NO_x}$ regret (lb/win.)", fontsize=6.4)
    ax_a1.legend(
        frameon=False, fontsize=4.95, loc="lower center", bbox_to_anchor=(1.12, 1.02), ncol=5, columnspacing=0.6
    )

    panel_header(
        fig,
        0.030,
        0.436,
        "b",
        r"EquivGrey-Net oracle afternoon $\mathrm{NO_x}$ decomposition & GCM-proxy regret quantiles",
        r"Left: Stack + BA grid across 8 optimizer rows (Min-$\mathrm{NO_x}$)  $\cdot$  Right: GCM-Proxy LP regret on separate USD & lb axes",
    )
    ax_b1 = fig.add_axes([0.200, 0.082, 0.335, 0.282])
    ax_b2_top = fig.add_axes([0.655, 0.194, 0.305, 0.170])
    ax_b2_bot = fig.add_axes([0.655, 0.082, 0.305, 0.064])
    style_axis(ax_b1, grid="x")
    style_axis(ax_b2_top, grid="x")
    style_axis(ax_b2_bot, grid="x")

    eq_mn = (
        s6[(s6["scoring_model"] == "EquivGrey-Net") & (s6["policy"] == "min_afternoon_nox")]
        .groupby("optimizer", as_index=False)[
            [
                "stack_afternoon_nox_lb",
                "grid_replacement_afternoon_nox_lb",
                "net_system_afternoon_nox_lb",
                "replay_regret",
            ]
        ]
        .mean()
    )
    opt_all_ord = [
        ("ISO MSG-UC", "ISO MSG-UC"),
        ("Matched-Menu CatBoost", "Matched CatBoost"),
        ("Proportional CatBoost", "Prop. CatBoost"),
        ("ConfigGraph-Spline", "CG-Spline MILP"),
        ("Proportional EquivGrey-Net", "Prop. EquivNet"),
        ("EquivGrey-Net GCM-Proxy LP", "EquivNet GCM-Proxy"),
        ("EquivGrey-Net Full-Replay MILP", "EquivNet Replay*"),
        ("EquivGrey-Net Epigraph MILP", "EquivNet Epigraph*"),
    ]
    yb = np.arange(len(opt_all_ord))
    for yi, (ok, _) in enumerate(opt_all_ord):
        ro = eq_mn[eq_mn["optimizer"] == ok]
        if not ro.empty:
            st_v = float(ro["stack_afternoon_nox_lb"].iloc[0])
            gr_v = float(ro["grid_replacement_afternoon_nox_lb"].iloc[0])
            nt_v = float(ro["net_system_afternoon_nox_lb"].iloc[0])
            fc_s = FJORD_DEEP if "Epigraph" in ok or "Replay" in ok else FJORD_MID
            ax_b1.barh(
                yi,
                st_v,
                height=0.56,
                facecolor=fc_s,
                edgecolor=CHARCOAL,
                lw=0.45,
                label="Onsite stack" if yi == 0 else None,
            )
            ax_b1.barh(
                yi,
                max(gr_v, 0.0),
                left=st_v,
                height=0.56,
                facecolor=OCHRE,
                edgecolor=CHARCOAL,
                lw=0.45,
                label="BA grid repl." if yi == 0 else None,
            )
            ax_b1.text(
                nt_v + 5.0,
                yi,
                f"{nt_v:.1f}",
                va="center",
                fontsize=4.9,
                fontweight="bold" if "Epigraph" in ok else "normal",
                color=CHARCOAL,
            )
    ax_b1.set_yticks(yb, [o[1] for o in opt_all_ord], fontsize=5.2)
    ax_b1.set_xlim(0, 675)
    ax_b1.set_xlabel(r"Mean afternoon $\mathrm{NO_x}$ (lb / window)", fontsize=6.1)
    ax_b1.legend(frameon=False, fontsize=5.1, loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2)

    # Show priced and minimum-NOₓ regret in their respective units.
    prx = s6[(s6["optimizer"] == "EquivGrey-Net GCM-Proxy LP") & (s6["scoring_model"] == "EquivGrey-Net")]
    pol_usd = [("Fuel-Min", "Fuel-Min"), ("$5,000/ton", "USD 5k/sh.t"), ("$15,000/ton", "USD 15k/sh.t")]
    yp_u = np.arange(len(pol_usd))[::-1]
    for yi, (pk, _) in zip(yp_u, pol_usd):
        sp_r = prx[prx["policy"] == pk]["replay_regret"].to_numpy()
        m_v = float(np.mean(sp_r)) if len(sp_r) else 0.0
        p95_v = float(np.quantile(sp_r, 0.95)) if len(sp_r) else 0.0
        ax_b2_top.barh(
            yi + 0.15,
            m_v,
            height=0.26,
            facecolor=FJORD,
            edgecolor=CHARCOAL,
            lw=0.45,
            label="Mean" if yi == yp_u[0] else None,
        )
        ax_b2_top.barh(
            yi - 0.15,
            p95_v,
            height=0.26,
            facecolor=tint(FJORD, 0.35),
            edgecolor=FJORD,
            lw=0.55,
            label="95th pct." if yi == yp_u[0] else None,
        )
        ax_b2_top.text(
            m_v * 1.15 + 0.4,
            yi + 0.15,
            f"${m_v:.0f}",
            va="center",
            ha="left",
            fontsize=4.65,
            fontweight="bold",
            color=CHARCOAL,
        )
        ax_b2_top.text(
            p95_v * 1.15 + 0.4,
            yi - 0.15,
            f"p95: ${p95_v:.0f}",
            va="center",
            ha="left",
            fontsize=4.45,
            color=MUTE,
        )

    ax_b2_top.set_xscale("symlog", linthresh=10.0, linscale=1.0)
    ax_b2_top.set_yticks(yp_u, [p[1] for p in pol_usd], fontsize=5.2)
    ax_b2_top.set_xlim(0, 9500)
    ax_b2_top.set_xticks([0, 10, 100, 1000, 3000], ["0", "10", "100", "1k", "3k"], fontsize=4.95)
    ax_b2_top.set_xlabel("Priced regret (USD / window, symlog)", fontsize=5.30, labelpad=1.5)
    ax_b2_top.legend(frameon=False, fontsize=4.9, loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2)

    sp_mn = prx[prx["policy"] == "min_afternoon_nox"]["replay_regret"].to_numpy()
    m_mn = float(np.mean(sp_mn)) if len(sp_mn) else 0.0
    p95_mn = float(np.quantile(sp_mn, 0.95)) if len(sp_mn) else 0.0
    ax_b2_bot.barh(0.15, m_mn, height=0.26, facecolor=ROSE, edgecolor=CHARCOAL, lw=0.45)
    ax_b2_bot.barh(-0.15, p95_mn, height=0.26, facecolor=tint(ROSE, 0.35), edgecolor=ROSE, lw=0.55)
    ax_b2_bot.text(
        m_mn + 0.10,
        0.15,
        f"{m_mn:.2f} lb",
        va="center",
        ha="left",
        fontsize=4.65,
        fontweight="bold",
        color=ROSE_DEEP,
    )
    ax_b2_bot.text(
        p95_mn + 0.10, -0.15, f"p95: {p95_mn:.1f} lb", va="center", ha="left", fontsize=4.45, color=MUTE
    )
    ax_b2_bot.set_yticks([0.0], [r"Min-$\mathrm{NO_x}$"], fontsize=5.2)
    ax_b2_bot.set_ylim(-0.42, 0.42)
    ax_b2_bot.set_xlim(0, max(p95_mn * 1.48, 3.6))
    ax_b2_bot.tick_params(axis="x", labelsize=4.95)
    ax_b2_bot.set_xlabel(r"Min-$\mathrm{NO_x}$ regret (lb / window)", fontsize=5.40, labelpad=1.5)

    fig.text(
        0.030,
        0.015,
        "*EquivGrey-Net Epigraph MILP generates continuous GCM-epigraph load-split candidates and selects the exact trajectory replay optimum over the shared candidate menu (identical to Full-Replay MILP: 0.00 menu regret).",
        fontsize=4.95,
        color=MUTE,
    )

    return save_figure(fig, fig_dir / "figS6_cross_oracle_milp_regret")
