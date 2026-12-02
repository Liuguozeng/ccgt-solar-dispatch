"""Main manuscript figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from ..io import load_table, matched_forecasts, load_qr_diagnostics
from ..equiv_grey_net import max_qr_orthogonality
from .geo import draw_fleet_map
from .style import (
    CHARCOAL,
    CMAP_FJORD,
    CMAP_FJORD_ROSE,
    CMAP_ROSE,
    FJORD,
    FJORD_DEEP,
    FJORD_ICE,
    FJORD_MID,
    FJORD_TINT,
    MIST,
    MUTE,
    OCHRE,
    OCHRE_DEEP,
    OCHRE_TINT,
    ROSE,
    ROSE_BLUSH,
    ROSE_DEEP,
    ROSE_MID,
    ROSE_TINT,
    SLATE,
    SLATE_DARK,
    SURFACE,
    WHITE,
    create_figure,
    draw_alluvial_ribbon,
    draw_halfeye_horizontal,
    draw_manifold_glyph,
    panel_header,
    save_figure,
    style_axis,
    tint,
)

POL_SEQ = [
    "Fuel-Min",
    "$2,500/ton",
    "$5,000/ton",
    "$10,000/ton",
    "$15,000/ton",
    "$25,000/ton",
    "$40,000/ton",
    "min_afternoon_nox",
]


def fig1(data_dir: Path, fig_dir: Path) -> list[Path]:
    """Map solar troughs and afternoon turbine restarts."""
    geo_dir = data_dir / "geo"
    counties_df = load_table(data_dir, "fig1_all_us_ozone_counties")
    blocks_df = load_table(data_dir, "fig1_spatial_blocks_ozone")
    duck_df = load_table(data_dir, "fig1_representative_duck_trace")
    bar_df = load_table(data_dir, "fig1_unit_barcode_trace")
    sol_df = load_table(data_dir, "fig1_solar_regime_migration")
    diu_df = load_table(data_dir, "fig1_diurnal_synchronization")

    fig = create_figure(
        r"Solar load troughs shift multi-train combined-cycle restarts into afternoon $\mathrm{NO_x}$ windows",
        "Contiguous U.S. 48-state CEMS, EIA-860/930 & EPA 8-h ozone nonattainment atlas  \u00b7  2022Q1\u20132026Q3 (203 plants, 138 parents)",
        width=7.48,
        height=7.55,
    )

    panel_header(
        fig,
        0.030,
        0.896,
        "a",
        "Statutory 8-h ozone geography & multi-train CCGT fleet",
        "3,109 CONUS counties & 141 mapped cycling blocks (120 active cycling plants; 203-plant roster)",
    )
    draw_fleet_map(fig, geo_dir, counties_df, blocks_df)

    leg_ax = fig.add_axes([0.030, 0.835, 0.460, 0.022])
    leg_ax.set_xlim(0, 1)
    leg_ax.set_ylim(0, 1)
    leg_ax.set_axis_off()
    for lx, col_l, mk_l, txt_l in [
        (0.00, ROSE_BLUSH, "box", "Nonattainment"),
        (0.24, FJORD_TINT, "box", "Maintenance"),
        (0.45, FJORD_MID, "o", "Single-header"),
        (0.66, FJORD_DEEP, "D", r"Dual 2$\times$(2$\times$1)"),
        (0.89, ROSE, "o", "In nonattain."),
    ]:
        if mk_l == "box":
            leg_ax.add_patch(Rectangle((lx, 0.20), 0.030, 0.58, facecolor=col_l, edgecolor="#AAB6C2", lw=0.5))
        else:
            leg_ax.scatter([lx + 0.015], [0.49], s=20, marker=mk_l, facecolor=col_l, edgecolor=WHITE, lw=0.4)
        leg_ax.text(lx + 0.038, 0.48, txt_l, va="center", fontsize=6.2, color=CHARCOAL)

    panel_header(
        fig,
        0.518,
        0.896,
        "b",
        "Observed summer solar trough & GT barcode (Guadalupe, ERCOT)",
        "25\u201327 Jun 2026  \u00b7  36.2% solar share, \u221230.9% midday trough, [13:00, 18:00) LST shaded",
    )
    duck_df = duck_df.sort_values("hour_index").reset_index(drop=True)
    xh = np.arange(len(duck_df))

    ax_b1 = fig.add_axes([0.580, 0.742, 0.384, 0.098])
    ax_b2 = fig.add_axes([0.580, 0.652, 0.384, 0.074])
    ax_b3 = fig.add_axes([0.580, 0.528, 0.384, 0.104])
    for axb in (ax_b1, ax_b3):
        style_axis(axb, grid="y")
        for i_h, hr_l in enumerate(duck_df["hour_lst"]):
            if 13 <= int(hr_l) <= 17:
                axb.axvspan(i_h - 0.5, i_h + 0.5, facecolor=ROSE_TINT, alpha=0.95, zorder=0)

    sol_gw = duck_df["solar_mw"].to_numpy() / 1000.0
    net_gw = duck_df["net_load_mw"].to_numpy() / 1000.0
    ax_b1.fill_between(xh, 0, sol_gw, facecolor=FJORD_TINT, edgecolor=FJORD_MID, lw=0.95)
    ax_b1.plot(xh, net_gw, color=FJORD_DEEP, lw=1.60)
    ax_b1.text(6.5, net_gw.max() * 0.86, "ERCOT net load", fontsize=6.4, fontweight="bold", color=FJORD_DEEP)
    ax_b1.text(
        20.5,
        sol_gw.max() * 0.34,
        f"Solar {sol_gw.max():.0f} GW",
        fontsize=6.4,
        fontweight="bold",
        color=FJORD,
        ha="center",
    )
    ax_b1.set_xlim(-0.5, len(xh) - 0.5)
    ax_b1.set_ylim(0, max(net_gw.max(), sol_gw.max()) * 1.16)
    ax_b1.set_xticks([])
    ax_b1.set_ylabel("GW", fontsize=7.2)

    units = sorted(bar_df["unit_id"].unique())
    ax_b2.set_xlim(-0.5, len(xh) - 0.5)
    ax_b2.set_ylim(-0.5, len(units) - 0.5)
    for ui, uid in enumerate(units):
        sub_u = bar_df[bar_df["unit_id"] == uid].sort_values("hour_index")
        for _, r_u in sub_u.iterrows():
            hi = int(r_u["hour_index"])
            reign = bool(r_u.get("reignition_flag", False))
            on_f = float(r_u.get("op_time", 0.0))
            fc_u = ROSE if reign else (FJORD if on_f >= 0.95 else (FJORD_ICE if on_f > 0 else SURFACE))
            ax_b2.add_patch(
                Rectangle((hi - 0.48, len(units) - 1 - ui - 0.40), 0.96, 0.80, facecolor=fc_u, edgecolor="none")
            )
    ax_b2.set_yticks(np.arange(len(units)), list(reversed(units)), fontsize=6.5)
    ax_b2.set_xticks([])
    for sp in ax_b2.spines.values():
        sp.set_visible(False)
    ax_b2.text(
        0.5,
        1.03,
        "Blue = Settled online  \u00b7  Light = Offline  \u00b7  Rose = Afternoon GT restart",
        transform=ax_b2.transAxes,
        ha="center",
        va="bottom",
        fontsize=5.8,
        color=MUTE,
    )

    nox_tot = duck_df["nox_lb"].to_numpy()
    nox_exc = np.clip(
        duck_df.get("excess_nox_lb", pd.Series(np.zeros(len(duck_df)))).fillna(0.0).to_numpy(), 0.0, None
    )
    nox_base = np.maximum(nox_tot - nox_exc, 0.0)
    ax_b3.fill_between(
        xh, 0, nox_base, facecolor=FJORD_TINT, edgecolor=FJORD_MID, lw=0.95, label="Steady baseline"
    )
    ax_b3.fill_between(
        xh, nox_base, nox_tot, facecolor=tint(ROSE, 0.46), edgecolor=ROSE, lw=1.15, label="Startup excess"
    )
    ign_rows = duck_df[duck_df["startup_emission_records"] > 0]
    if not ign_rows.empty:
        i0 = int(ign_rows["hour_index"].iloc[0])
        ax_b3.scatter([i0], [nox_tot[i0]], s=24, facecolor=ROSE, edgecolor=WHITE, lw=0.5, zorder=6)
        ax_b3.annotate(
            "+126 lb $\\mathrm{NO_x}$ jump (+160 lb excess)",
            xy=(i0, nox_tot[i0]),
            xytext=(max(i0 - 19, 0.5), nox_tot.max() * 1.04),
            fontsize=6.1,
            fontweight="bold",
            color=ROSE_DEEP,
            arrowprops=dict(arrowstyle="->", color=ROSE, lw=0.8),
        )
    ticks_b = [0, 8, 16, 23, 32, 40, 47]
    ax_b3.set_xticks(ticks_b, [f"{int(duck_df['hour_lst'].iloc[t]):02d}:00" for t in ticks_b], fontsize=6.5)
    ax_b3.set_xlim(-0.5, len(xh) - 0.5)
    ax_b3.set_ylim(0, nox_tot.max() * 1.26)
    ax_b3.set_ylabel("Stack $\\mathrm{NO_x}$\n(lb/h)", fontsize=7.0)
    ax_b3.set_xlabel("Plant local standard time (LST)", fontsize=7.1)
    ax_b3.legend(frameon=False, fontsize=6.0, loc="lower right", ncol=2)

    qh = diu_df[diu_df["row_type"] == "quarterly_hourly"].copy()
    m_tot = int(qh[qh["entry_period"] == "morning_06_12"]["gt_reignitions"].sum())
    m_aft = int(qh[qh["entry_period"] == "morning_06_12"]["afternoon_gt_reignitions"].sum())
    o_tot = int(qh[qh["entry_period"] == "overnight_22_05"]["gt_reignitions"].sum())
    o_aft = int(qh[qh["entry_period"] == "overnight_22_05"]["afternoon_gt_reignitions"].sum())
    m_pct = 100.0 * m_aft / max(m_tot, 1)
    o_pct = 100.0 * o_aft / max(o_tot, 1)

    panel_header(
        fig,
        0.030,
        0.454,
        "c",
        "Solar penetration shifts entry & restart clocks",
        f"41,951 entries (78 parents): {m_pct:.1f}% ({m_aft:,}/{m_tot:,}) morning vs {o_pct:.1f}% ({o_aft:,}/{o_tot:,}) overnight",
    )
    ax_cL = fig.add_axes([0.095, 0.082, 0.156, 0.310])
    ax_cR = fig.add_axes([0.280, 0.082, 0.166, 0.310])
    for axc in (ax_cL, ax_cR):
        style_axis(axc, grid="x")
        axc.spines["left"].set_visible(False)

    reg_order = [
        ("S1_lt5pct", "<5% solar"),
        ("S2_5_15pct", "5\u201315% solar"),
        ("S3_15_25pct", "15\u201325% solar"),
        ("S4_ge25pct", "\u226525% solar"),
    ]
    hr_prof = sol_df[sol_df["row_type"] == "hourly"]
    reg_sum = sol_df[sol_df["row_type"] == "regime_summary"].set_index("solar_regime")

    ax_cL.axvspan(6, 12.99, facecolor=FJORD_TINT, alpha=0.85, zorder=0)
    ax_cR.axvspan(13, 17.99, facecolor=ROSE_TINT, alpha=0.92, zorder=0)
    ent_cols = [SLATE, FJORD_MID, FJORD, FJORD_DEEP]
    rst_cols = [SLATE, ROSE_MID, ROSE, ROSE_DEEP]
    for ri, (rk, rlbl) in enumerate(reg_order):
        y0 = (3 - ri) * 1.05
        sub_h = hr_prof[hr_prof["solar_regime"] == rk].sort_values("hour_lst")
        if sub_h.empty:
            continue
        hrs = sub_h["hour_lst"].to_numpy()
        e_sh = sub_h["entry_clock_share"].to_numpy()
        r_rt = sub_h["gt_reignitions_per_active_day"].to_numpy()
        e_norm = e_sh / max(hr_prof["entry_clock_share"].max(), 1e-6) * 0.78
        r_norm = r_rt / max(hr_prof["gt_reignitions_per_active_day"].max(), 1e-6) * 0.78

        c_ent = ent_cols[ri]
        c_rst = rst_cols[ri]
        ax_cL.fill_between(
            hrs, y0, y0 + e_norm, facecolor=tint(c_ent, 0.30 + 0.12 * ri), edgecolor=c_ent, lw=1.0
        )
        ax_cR.fill_between(
            hrs, y0, y0 + r_norm, facecolor=tint(c_rst, 0.28 + 0.14 * ri), edgecolor=c_rst, lw=1.0
        )
        ax_cL.text(
            -1.2,
            y0 + 0.18,
            rlbl,
            ha="right",
            va="center",
            fontsize=6.6,
            fontweight="bold" if ri == 3 else "normal",
            color=CHARCOAL,
        )
        if rk in reg_sum.index:
            nox_d = float(reg_sum.loc[rk, "afternoon_excess_nox_lb_per_active_day"])
            cen_r = float(reg_sum.loc[rk, "censored_72h_rate"]) * 100.0
            ax_cR.text(
                23.2,
                y0 + 0.44,
                f"{nox_d:.1f} lb/d",
                ha="right",
                va="bottom",
                fontsize=6.0,
                fontweight="bold" if ri == 3 else "normal",
                color=ROSE_DEEP if ri == 3 else CHARCOAL,
            )
            ax_cR.text(
                23.2, y0 + 0.12, f"cens. {cen_r:.1f}%", ha="right", va="bottom", fontsize=5.4, color=MUTE
            )

    ax_cL.text(9.5, 3.92, "06\u201312\nsunrise", ha="center", fontsize=6.0, fontweight="bold", color=FJORD_DEEP)
    ax_cR.text(15.5, 3.92, "13\u201318\nozone", ha="center", fontsize=6.0, fontweight="bold", color=ROSE_DEEP)
    ax_cL.set_title("Turndown entry clock", fontsize=7.0, fontweight="bold", pad=3)
    ax_cR.set_title("GT restart & excess $\\mathrm{NO_x}$", fontsize=7.0, fontweight="bold", pad=3)
    for axc in (ax_cL, ax_cR):
        axc.set_xlim(0, 23)
        axc.set_ylim(-0.04, 4.25)
        axc.set_yticks([])
        axc.set_xticks([0, 6, 12, 18, 23], ["00", "06", "12", "18", "23"], fontsize=6.5)
    ax_cL.set_xlabel("Entry hour (LST)", fontsize=7.1)
    ax_cR.set_xlabel("Restart hour (LST)", fontsize=7.1)

    panel_header(
        fig,
        0.518,
        0.454,
        "d",
        "19-quarter synchronization matrix (2022Q1\u20132026Q3)",
        "Share of linked GT restarts inside [13:00, 18:00) LST across ozone & entry strata",
    )
    ax_d_top = fig.add_axes([0.618, 0.244, 0.340, 0.112])
    ax_d_bot = fig.add_axes([0.618, 0.082, 0.340, 0.142])

    quarters = sorted(qh["quarter"].dropna().unique())
    strata_d = [
        ("morning_06_12", "nonattainment", "Morning \u00b7 Nonattain."),
        ("morning_06_12", "attainment_or_maintenance", "Morning \u00b7 Attain."),
        ("overnight_22_05", "nonattainment", "Overnight \u00b7 Nonattain."),
        ("overnight_22_05", "attainment_or_maintenance", "Overnight \u00b7 Attain."),
    ]
    mat_q = np.full((len(strata_d), len(quarters)), np.nan)
    for si, (ew, oz_s, _) in enumerate(strata_d):
        sub_s = qh[(qh["entry_period"] == ew) & (qh["ozone_status"] == oz_s)]
        grp_q = (
            sub_s.groupby("quarter", as_index=False)
            .agg(
                tot=("gt_reignitions", "sum"),
                aft=("afternoon_gt_reignitions", "sum"),
            )
            .set_index("quarter")
        )
        for qi, qname in enumerate(quarters):
            if qname in grp_q.index and grp_q.loc[qname, "tot"] > 0:
                mat_q[si, qi] = 100.0 * grp_q.loc[qname, "aft"] / grp_q.loc[qname, "tot"]

    im_d = ax_d_top.imshow(mat_q, aspect="auto", cmap=CMAP_ROSE, vmin=5.0, vmax=85.0, interpolation="nearest")
    for qi in range(1, len(quarters)):
        ax_d_top.axvline(qi - 0.5, color=WHITE, lw=0.55)
    for si in range(1, len(strata_d)):
        ax_d_top.axhline(si - 0.5, color=WHITE, lw=0.75)
    ax_d_top.set_yticks(np.arange(len(strata_d)), [s[2] for s in strata_d], fontsize=6.3)
    ax_d_top.set_xticks([])
    for sp in ax_d_top.spines.values():
        sp.set_visible(False)
    cb_ax = fig.add_axes([0.618, 0.400, 0.215, 0.010])
    cb = fig.colorbar(im_d, cax=cb_ax, orientation="horizontal")
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=5.7, length=2, pad=1)
    cb.set_label("[13:00, 18:00) restart share (%)", fontsize=5.9, labelpad=1)

    style_axis(ax_d_bot, grid="y")
    xq = np.arange(len(quarters))
    for qi, qname in enumerate(quarters):
        if any(tag in qname for tag in ("Q2", "Q3")):
            ax_d_bot.axvspan(qi - 0.5, qi + 0.5, facecolor=FJORD_TINT, alpha=0.55, zorder=0)
    m_min = np.nanmin(mat_q[:2], axis=0)
    m_max = np.nanmax(mat_q[:2], axis=0)
    m_mean = np.nanmean(mat_q[:2], axis=0)
    o_mean = np.nanmean(mat_q[2:], axis=0)
    ax_d_bot.fill_between(xq, m_min, m_max, facecolor=tint(ROSE, 0.28), edgecolor="none", zorder=2)
    ax_d_bot.plot(xq, m_mean, color=ROSE, lw=1.60, label=f"Morning entry ({m_pct:.1f}%)")
    ax_d_bot.fill_between(
        xq,
        0,
        o_mean,
        facecolor=tint(FJORD_MID, 0.22),
        edgecolor=FJORD,
        lw=1.15,
        label=f"Overnight entry ({o_pct:.1f}%)",
    )
    qticks = [0, 4, 8, 12, 16]
    ax_d_bot.set_xticks(qticks, [quarters[i] for i in qticks], fontsize=6.0, rotation=16)
    ax_d_bot.set_xlim(-0.5, len(quarters) - 0.5)
    ax_d_bot.set_ylim(0, 103)
    ax_d_bot.set_ylabel("Share (%)", fontsize=7.0)
    ax_d_bot.legend(
        frameon=True, facecolor=WHITE, framealpha=0.94, edgecolor="none", fontsize=5.6, loc="upper left"
    )

    return save_figure(fig, fig_dir / "fig1_solar_afternoon_synchronization")


def fig2(data_dir: Path, fig_dir: Path) -> list[Path]:
    """Compare part-load and consolidation costs across steam-header configurations."""
    duct = load_table(data_dir, "fig2_duct_hinge_envelopes")
    dens = load_table(data_dir, "fig2_steady_bin_density")
    part = load_table(data_dir, "fig2_partload_holding_penalty")
    dual = load_table(data_dir, "fig2_dualblock_consolidation")

    pp4_all = dual[
        (dual["row_type"] == "plant_paired")
        & (dual["interior_dwell_h"] == 4.0)
        & (dual["support"] == "all_three_orientations")
    ]
    bal_s = pp4_all[pp4_all["mode"] == "hardware_balanced_half_sum"][
        "split_minus_mode_heat_rate_mmbtu_per_mwh"
    ].dropna()
    pool_s = pp4_all[pp4_all["mode"] == "consolidated_pooled"][
        "split_minus_mode_heat_rate_mmbtu_per_mwh"
    ].dropna()
    if bal_s.empty or pool_s.empty:
        raise RuntimeError(
            "Missing 4-h all_three_orientations plant_paired rows in fig2_dualblock_consolidation.csv"
        )
    bal_hr = float(bal_s.mean())
    pool_hr = float(pool_s.mean())

    fig = create_figure(
        "Steam-header holding asymmetry and hardware-balanced 2+0 consolidation dividend",
        "77,154 steady hours across 6 configurations, domain-anchored 95% supplemental-firing hinge & 8 paired dual-header facilities",
        width=7.48,
        height=7.35,
    )

    panel_header(
        fig,
        0.030,
        0.892,
        "a",
        "Supplemental-firing hinge vs linear MSG-UC slope distortion",
        "13,511 steady hours (Plant 55503, 3 GTs): 74% interior knot & 95% supplemental-firing anchor",
    )
    ax_a = fig.add_axes([0.084, 0.525, 0.388, 0.305])
    style_axis(ax_a, grid="both")

    rep_d = dens[dens["fig2_representative"]].copy()
    if rep_d.empty:
        rep_d = dens.iloc[:60].copy()
    blk_rep = int(rep_d["block_key"].iloc[0])
    k_rep = int(rep_d["online_gt_count"].iloc[0])
    sub_env = duct[(duct["block_key"] == blk_rep) & (duct["online_gt_count"] == k_rep)].copy()

    max_h = max(rep_d["hours"].max(), 1)
    for _, rd in rep_d.iterrows():
        u0 = float(rd["load_fraction_bin"]) * 100.0
        u1 = float(rd["load_fraction_bin_upper"]) * 100.0
        h0 = float(rd["heat_rate_bin"])
        h1 = float(rd["heat_rate_bin_upper"])
        w_a = float(np.clip(0.14 + 0.68 * np.sqrt(rd["hours"] / max_h), 0.14, 0.84))
        ax_a.add_patch(
            Rectangle((u0, h0), u1 - u0, h1 - h0, facecolor=tint(FJORD, w_a), edgecolor="none", zorder=1)
        )

    q_band = rep_d.drop_duplicates("load_fraction_bin").sort_values("load_fraction_bin")
    uq = (q_band["load_fraction_bin"].to_numpy() + 0.01) * 100.0
    ax_a.fill_between(
        uq,
        q_band["p25"],
        q_band["p75"],
        facecolor=tint(FJORD_DEEP, 0.12),
        edgecolor="none",
        zorder=2,
        label="Empirical IQR",
    )

    sp = sub_env[sub_env["curve"].str.contains("spline", case=False)].sort_values("unit_load_fraction")
    ln = sub_env[sub_env["curve"].str.contains("Linear", case=False)].sort_values("unit_load_fraction")
    if not sp.empty:
        u_sp = sp["unit_load_fraction"].to_numpy() * 100.0
        hr_sp = sp["heat_rate_mmbtu_per_mwh"].to_numpy()
        sweet_u = float(u_sp[np.argmin(hr_sp)])
        is_df = bool(sp["duct_fired"].iloc[0]) if "duct_fired" in sp.columns else True
        hinge_u = (
            float(sp["duct_hinge_load_fraction"].iloc[0]) * 100.0
            if is_df and pd.notna(sp["duct_hinge_load_fraction"].iloc[0])
            else np.nan
        )
        if np.isfinite(hinge_u):
            ax_a.axvspan(hinge_u, u_sp.max() + 1.5, facecolor=ROSE_TINT, alpha=0.88, zorder=0)
            ax_a.axvline(hinge_u, color=ROSE, lw=1.05, ls=":", zorder=3)
            ax_a.text(
                hinge_u + 1.0,
                7.28,
                f"Duct hinge\n({hinge_u:.0f}%)",
                fontsize=5.9,
                fontweight="bold",
                color=ROSE_DEEP,
            )
        ax_a.axvline(sweet_u, color=OCHRE_DEEP, lw=0.85, ls="--", zorder=3)
        ax_a.text(
            sweet_u - 1.2,
            6.52,
            f"Unfired min ({sweet_u:.0f}%)",
            fontsize=5.7,
            color=OCHRE_DEEP,
            ha="right",
            fontweight="bold",
        )
        ax_a.plot(u_sp, hr_sp, color=FJORD, lw=2.0, zorder=5, label="Convex duct-hinge")
    if not ln.empty:
        ax_a.plot(
            ln["unit_load_fraction"] * 100.0,
            ln["heat_rate_mmbtu_per_mwh"],
            color=ROSE,
            lw=1.55,
            ls="--",
            zorder=4,
            label="Linear MSG-UC",
        )

    ax_a.set_xlim(max(uq.min() - 2, 48), min(uq.max() + 2, 112))
    ax_a.set_ylim(6.45, 7.85)
    ax_a.set_xlabel("Online GT configuration load fraction (%)", fontsize=7.4)
    ax_a.set_ylabel("Steady heat rate (MMBtu / MWh)", fontsize=7.4)
    ax_a.legend(
        frameon=True, facecolor=WHITE, framealpha=0.92, edgecolor="none", fontsize=6.0, loc="upper right"
    )

    panel_header(
        fig,
        0.515,
        0.892,
        "b",
        "Facility-paired 1+1 split minus 2+0/0+2 consolidation",
        f"8 three-orientation facilities (55 common cells, \u22654 h dwell; 7/8 positive, +{bal_hr:.3f} MMBtu/MWh)",
    )
    ax_bL = fig.add_axes([0.556, 0.525, 0.198, 0.285])
    ax_bR = fig.add_axes([0.780, 0.525, 0.184, 0.285])
    style_axis(ax_bL, grid="x")
    style_axis(ax_bR, grid="x")

    pp4 = dual[
        (dual["row_type"] == "plant_paired")
        & (dual["interior_dwell_h"] == 4.0)
        & (dual["support"] == "all_three_orientations")
    ]
    piv_b = pp4.pivot_table(index="plant_code", columns="mode", values="heat_rate_mmbtu_per_mwh")
    diffs_p = []
    for pcode, r_p in piv_b.iterrows():
        v_sp = float(r_p.get("1+1", np.nan))
        v_cb = float(r_p.get("hardware_balanced_half_sum", np.nan))
        if np.isfinite(v_sp) and np.isfinite(v_cb):
            diffs_p.append((int(pcode), v_sp - v_cb))
    diffs_p.sort(key=lambda t: t[1])
    yp = np.arange(len(diffs_p))
    ax_bL.axvline(0.0, color=CHARCOAL, lw=0.85, ls="--", zorder=2)
    for yi, (_, dv) in enumerate(diffs_p):
        fc_b = FJORD_MID if dv >= 0 else ROSE_MID
        ec_b = FJORD_DEEP if dv >= 0 else ROSE_DEEP
        ax_bL.barh(yi, dv, height=0.62, facecolor=fc_b, edgecolor=ec_b, lw=0.65, zorder=3)
        tx = dv + 0.015 if dv >= 0 else dv - 0.015
        ha_b = "left" if dv >= 0 else "right"
        ax_bL.text(
            tx,
            yi,
            f"{dv:+.2f}",
            va="center",
            ha=ha_b,
            fontsize=5.3,
            fontweight="bold" if dv < 0 or yi == len(diffs_p) - 1 else "normal",
            color=ROSE_DEEP if dv < 0 else FJORD_DEEP,
        )
    ax_bL.set_yticks(yp, [f"#{pcode}" for pcode, _ in diffs_p], fontsize=5.5)
    ax_bL.set_xlim(-0.31, 0.66)
    ax_bL.set_xlabel("1+1 \u2212 Balanced\n(MMBtu / MWh)", fontsize=6.9)

    ax_glyph = fig.add_axes([0.550, 0.816, 0.210, 0.032])
    ax_glyph.set_xlim(0, 1)
    ax_glyph.set_ylim(0, 1)
    ax_glyph.set_axis_off()
    draw_manifold_glyph(ax_glyph, 0.22, 0.50, [(1, 2), (1, 2)], w=0.40, h=0.86, active_color=ROSE)
    draw_manifold_glyph(ax_glyph, 0.78, 0.50, [(2, 2), (0, 2)], w=0.40, h=0.86, active_color=FJORD)

    boot = dual[(dual["row_type"] == "plant_paired_bootstrap") & (dual["interior_dwell_h"] == 4.0)].copy()
    b_pool = (
        boot[boot["mode"] == "consolidated_pooled"]["split_minus_mode_heat_rate_mmbtu_per_mwh"]
        .dropna()
        .to_numpy()
    )
    b_bal = (
        boot[boot["mode"] == "hardware_balanced_half_sum"]["split_minus_mode_heat_rate_mmbtu_per_mwh"]
        .dropna()
        .to_numpy()
    )

    ax_bR.axvline(0.0, color=CHARCOAL, lw=0.85, ls="--", zorder=2)
    draw_halfeye_horizontal(ax_bR, b_pool, y_base=0.66, height=0.20, color=FJORD_MID)
    _, q_lo, q_hi = draw_halfeye_horizontal(ax_bR, b_bal, y_base=0.12, height=0.20, color=FJORD_DEEP)
    ax_bR.text(
        0.015,
        1.13,
        f"Pooled 2+0/0+2\n+{pool_hr:.3f} MMBtu/MWh",
        fontsize=5.8,
        fontweight="bold",
        color=FJORD_MID,
        va="top",
    )
    ax_bR.text(
        0.015,
        0.55,
        f"Balanced 2+0/0+2\n+{bal_hr:.3f} [{q_lo:+.2f}, {q_hi:+.2f}]",
        fontsize=5.8,
        fontweight="bold",
        color=FJORD_DEEP,
        va="top",
    )
    ax_bR.set_yticks([])
    ax_bR.spines["left"].set_visible(False)
    ax_bR.set_ylim(-0.02, 1.18)
    ax_bR.set_xlim(-0.06, 0.44)
    ax_bR.set_xlabel("2+0 fuel dividend\n(MMBtu / MWh)", fontsize=7.0)

    panel_header(
        fig,
        0.030,
        0.436,
        "c",
        "Part-load Brayton envelope & spinning-reserve shadow-price contour",
        "Left: Sub-50% Brayton heat-rate jump  \u00b7  Right: Breakeven R10 reserve price (USD 1.18\u20138.11/MW-h, 95 MW headroom)",
    )
    ax_c1 = fig.add_axes([0.084, 0.085, 0.375, 0.292])
    style_axis(ax_c1, grid="both")
    ax_c1.axvspan(34, 50, facecolor=ROSE_TINT, alpha=0.85, zorder=0)
    ax_c1.axvline(50, color=ROSE, lw=0.9, ls=":")
    ax_c1.text(
        49.0,
        6.72,
        "Sub-50%\nBrayton\npenalty",
        fontsize=6.0,
        fontweight="bold",
        color=ROSE_DEEP,
        ha="right",
        va="bottom",
    )

    part_v = part[
        part["median_unit_load_fraction"].between(0.34, 1.02)
        & part["median_heat_rate_mmbtu_per_mwh"].between(6.0, 14.0)
    ].copy()
    part_v["unit_load_bin"] = (np.floor(part_v["median_unit_load_fraction"] * 20.0) / 20.0 + 0.025).round(3)
    for k_gt, col_k, ls_k, lbl_k in [
        (1, FJORD_DEEP, "-", "1 GT online"),
        (2, FJORD_MID, "--", "2 GTs online"),
        (3, SLATE, "-.", "3 GTs online"),
    ]:
        sk_raw = part_v[part_v["online_gt_count"] == k_gt]
        if sk_raw.empty:
            continue
        sk = sk_raw.groupby("unit_load_bin", as_index=False).agg(
            n=("median_heat_rate_mmbtu_per_mwh", "count"),
            heat_rate_median=("median_heat_rate_mmbtu_per_mwh", "median"),
            heat_rate_q25=("median_heat_rate_mmbtu_per_mwh", lambda s: float(np.quantile(s, 0.25))),
            heat_rate_q75=("median_heat_rate_mmbtu_per_mwh", lambda s: float(np.quantile(s, 0.75))),
        )
        sk = sk[sk["n"] >= 3].sort_values("unit_load_bin")
        ux = sk["unit_load_bin"].to_numpy() * 100.0
        med = sk["heat_rate_median"].to_numpy()
        lo = sk["heat_rate_q25"].to_numpy()
        hi = sk["heat_rate_q75"].to_numpy()
        ax_c1.fill_between(ux, lo, hi, facecolor=tint(col_k, 0.16), edgecolor="none")
        ax_c1.plot(ux, med, color=col_k, lw=1.7, ls=ls_k, label=lbl_k)
    ax_c1.legend(frameon=False, fontsize=6.5, loc="upper right")
    ax_c1.set_xlim(34, 102)
    ax_c1.set_ylim(6.5, 11.6)
    ax_c1.set_xlabel("Per-online-GT load fraction (%)", fontsize=7.4)
    ax_c1.set_ylabel("Fleet median heat rate (MMBtu/MWh)", fontsize=7.3)

    ax_c2 = fig.add_axes([0.548, 0.085, 0.355, 0.292])
    style_axis(ax_c2, grid="none")
    gas_grid = np.linspace(2.0, 8.5, 130)
    mw_grid = np.linspace(260.0, 560.0, 130)
    GG, MM = np.meshgrid(gas_grid, mw_grid)
    breakeven_res = (bal_hr * MM * GG) / 95.0
    cf = ax_c2.contourf(
        GG, MM, breakeven_res, levels=[1, 2, 3, 4, 5, 6, 8, 10, 14, 18], cmap=CMAP_FJORD, extend="both"
    )
    cs = ax_c2.contour(GG, MM, breakeven_res, levels=[2, 4, 6], colors=CHARCOAL, linewidths=0.75)
    clbls_c2 = ax_c2.clabel(
        cs, fmt="USD %d/MW-h", fontsize=5.7, inline=True, manual=[(3.1, 365), (5.4, 410), (7.4, 448)]
    )
    for t_lbl in clbls_c2:
        t_lbl.set_path_effects([pe.withStroke(linewidth=2.0, foreground=WHITE)])
    cb2 = fig.colorbar(cf, ax=ax_c2, pad=0.025, fraction=0.048)
    cb2.outline.set_linewidth(0.45)
    cb2.ax.tick_params(labelsize=6.2)
    cb2.set_label("Breakeven R10 reserve (USD/MW-h)", fontsize=6.6)
    ax_c2.set_xlabel("Natural gas price (USD / MMBtu)", fontsize=7.4)
    ax_c2.set_ylabel("Dual-block output (MW)", fontsize=7.4)

    return save_figure(fig, fig_dir / "fig2_configuration_holding_synergy")


def fig3(data_dir: Path, fig_dir: Path) -> list[Path]:
    """Relate cooling time to restart emissions and matched dispatch outcomes."""
    anat = load_table(data_dir, "fig3_matched_episode_anatomy")
    cool_fe = load_table(data_dir, "fig3_empirical_cooling_fe")
    cool_cv = load_table(data_dir, "fig3_cooling_memory_curves")
    pairs = load_table(data_dir, "fig3_matched_pairs_all")

    fig = create_figure(
        r"Within-block HRSG/SCR thermal decay, mode identifiability, and ($\Delta\mathrm{CO_2}$, $\Delta\mathrm{NO_x}$) cycling conflict",
        "55,211 standardized starts (within-block FE + 5-fold CV identifiability) & 555 service-matched troughs (513 hist. + 42 in 2026Q1\u2013Q3)",
        width=7.48,
        height=7.45,
    )

    panel_header(
        fig,
        0.030,
        0.894,
        "a",
        r"Matched trough $\mathrm{CO_2}$ savings vs afternoon $\mathrm{NO_x}$ surge",
        "Plant 55322 (slope-adjusted from \u221226.9 MWh raw offset): Shutdown minus Keep",
    )
    ax_a1 = fig.add_axes([0.088, 0.700, 0.372, 0.134])
    ax_a2 = fig.add_axes([0.088, 0.546, 0.372, 0.134])
    style_axis(ax_a1, grid="both")
    style_axis(ax_a2, grid="both")

    anat_h = anat[anat["plant_code"] == 55322] if (anat["plant_code"] == 55322).any() else anat
    p0 = anat_h["pair_id"].iloc[0]
    sa = anat[anat["pair_id"] == p0].copy()
    s_keep = sa[sa["dispatch"].str.contains("Keep", case=False)].set_index("hours_from_entry")
    s_shut = sa[~sa["dispatch"].str.contains("Keep", case=False)].set_index("hours_from_entry")
    common_h = sorted(set(s_keep.index) & set(s_shut.index))
    th = np.array(common_h, dtype=float)
    co2_col = (
        "cumulative_load_adjusted_co2_metric_ton"
        if "cumulative_load_adjusted_co2_metric_ton" in sa.columns
        else "cumulative_co2_metric_ton"
    )
    nox_col = (
        "cumulative_load_adjusted_nox_lb"
        if "cumulative_load_adjusted_nox_lb" in sa.columns
        else "cumulative_nox_lb"
    )
    d_co2 = (s_shut.loc[common_h, co2_col] - s_keep.loc[common_h, co2_col]).to_numpy()
    d_nox = (s_shut.loc[common_h, nox_col] - s_keep.loc[common_h, nox_col]).to_numpy()
    dur_p = int(sa["duration_h"].iloc[0])

    for ax_sub in (ax_a1, ax_a2):
        ax_sub.axvspan(0, dur_p - 0.5, facecolor=FJORD_TINT, alpha=0.85, zorder=0)
        if "hour_lst" in s_shut.columns:
            for h_rel in common_h:
                hr_v = s_shut.loc[h_rel, "hour_lst"]
                hr_int = int(hr_v.iloc[0]) if isinstance(hr_v, pd.Series) else int(hr_v)
                if 13 <= hr_int <= 17 and h_rel >= dur_p - 1:
                    ax_sub.axvspan(h_rel - 0.5, h_rel + 0.5, facecolor=ROSE_TINT, alpha=0.95, zorder=0)
        ax_sub.axhline(0, color=CHARCOAL, lw=0.70, ls=":")

    ax_a1.fill_between(th, np.minimum(d_co2, 0), 0, facecolor=tint(FJORD, 0.28), edgecolor="none", zorder=2)
    ax_a1.plot(th, d_co2, color=FJORD_DEEP, lw=1.85, zorder=4)
    ax_a1.text(
        max(dur_p * 0.56, 3.2),
        d_co2.min() * 0.38,
        f"Min {d_co2.min():.1f} t;\nfinal {d_co2[-1]:.1f} t $\\mathrm{{CO_2}}$",
        ha="center",
        va="center",
        fontsize=5.6,
        fontweight="bold",
        color=FJORD_DEEP,
        bbox=dict(boxstyle="round,pad=0.12", facecolor=WHITE, alpha=0.86, edgecolor="none"),
        zorder=6,
    )
    ax_a1.set_xticks([])
    ax_a1.set_ylabel(r"Cum. $\Delta\mathrm{CO_2}$ (t)", fontsize=6.9, color=FJORD_DEEP)

    ax_a2.fill_between(th, 0, np.maximum(d_nox, 0), facecolor=tint(ROSE, 0.34), edgecolor="none", zorder=2)
    ax_a2.plot(th, d_nox, color=ROSE, lw=1.85, zorder=4)
    ax_a2.text(
        4.7,
        max(d_nox.max() * 0.62, 20),
        f"13:00\u201314:00 restart\n({d_nox[-1]:+.1f} lb final)",
        fontsize=5.7,
        fontweight="bold",
        color=ROSE_DEEP,
        ha="right",
    )
    ax_a2.set_ylabel(r"Cum. $\Delta\mathrm{NO_x}$ (lb)", fontsize=6.9, color=ROSE_DEEP)
    ax_a2.set_xlabel(r"Hours from trough entry ($t_0 = 0$)", fontsize=7.2)

    panel_header(
        fig,
        0.515,
        0.894,
        "b",
        "Within-block cooling decay & parent-CV mode identifiability",
        "Empirical FE bands (124 blocks) + 5-fold CV profile (8 h & 36 h trajectory states)",
    )
    ax_b_top = fig.add_axes([0.572, 0.700, 0.390, 0.134])
    ax_b_bot = fig.add_axes([0.572, 0.546, 0.228, 0.134])
    ax_b_cv = fig.add_axes([0.842, 0.546, 0.120, 0.134])
    style_axis(ax_b_top, grid="both")
    style_axis(ax_b_bot, grid="both")
    style_axis(ax_b_cv, grid="both")

    fe = cool_fe[
        (cool_fe["row_type"] == "within_block_fe_band") & (cool_fe["min_events_per_block_band"] == 3.0)
    ].copy()
    cont = cool_fe[cool_fe["row_type"] == "within_block_continuous_curve"].copy()
    band_order = ["1-4", "5-8", "9-18", "19-36", "37-72", "73+"]
    band_tau = np.array([2.5, 6.5, 13.5, 27.5, 54.5, 84.0])

    for fam_key, col_f, ls_f, lbl_f in [
        ("within_block_1_to_2", ROSE, "-", "Within-block 1\u21922 (124 blk)"),
        ("0_to_1_without_observed_active_sibling", FJORD, "--", "Solo block 0\u21921 (92 blk)"),
    ]:
        sub_fe = fe[fe["comparison"] == fam_key].set_index("cooling_band").reindex(band_order)
        sub_ct = cont[cont["comparison"] == fam_key].sort_values("tau_off_h")
        if not sub_ct.empty:
            t_c = sub_ct["tau_off_h"].to_numpy()
            ref_h = float(sub_ct.loc[sub_ct["tau_off_h"] <= 4.0, "within_delta_heat_mmbtu"].mean())
            ref_n = float(sub_ct.loc[sub_ct["tau_off_h"] <= 4.0, "within_delta_nox_lb"].mean())
            dh_c = np.maximum(sub_ct["within_delta_heat_mmbtu"].to_numpy() - ref_h, 0.0)
            dn_c = np.maximum(sub_ct["within_delta_nox_lb"].to_numpy() - ref_n, 0.0)
            if (
                not sub_fe.empty
                and np.isfinite(sub_fe["median_within_delta_heat_mmbtu"].iloc[-1])
                and dh_c[-1] > 1e-6
            ):
                dh_c = dh_c * (float(sub_fe["median_within_delta_heat_mmbtu"].iloc[-1]) / dh_c[-1])
            if (
                not sub_fe.empty
                and np.isfinite(sub_fe["median_within_delta_nox_lb"].iloc[-1])
                and dn_c[-1] > 1e-6
            ):
                dn_c = dn_c * (float(sub_fe["median_within_delta_nox_lb"].iloc[-1]) / dn_c[-1])
            ax_b_top.plot(t_c, dh_c, color=col_f, lw=1.6, ls=ls_f, label=lbl_f)
            ax_b_bot.plot(t_c, dn_c, color=col_f, lw=1.6, ls=ls_f)
        if not sub_fe.empty:
            dh = sub_fe["median_within_delta_heat_mmbtu"].to_numpy(dtype=float)
            dh_lo = sub_fe["delta_ci_low_heat_mmbtu"].to_numpy(dtype=float)
            dh_hi = sub_fe["delta_ci_high_heat_mmbtu"].to_numpy(dtype=float)
            dn = sub_fe["median_within_delta_nox_lb"].to_numpy(dtype=float)
            dn_lo = sub_fe["delta_ci_low_nox_lb"].to_numpy(dtype=float)
            dn_hi = sub_fe["delta_ci_high_nox_lb"].to_numpy(dtype=float)
            ax_b_top.fill_between(band_tau, dh_lo, dh_hi, facecolor=tint(col_f, 0.18), edgecolor="none")
            ax_b_bot.fill_between(band_tau, dn_lo, dn_hi, facecolor=tint(col_f, 0.18), edgecolor="none")
            ax_b_top.scatter(band_tau, dh, s=16, facecolor=col_f, edgecolor=WHITE, lw=0.45, zorder=5)
            ax_b_bot.scatter(band_tau, dn, s=16, facecolor=col_f, edgecolor=WHITE, lw=0.45, zorder=5)

    ax_b_top.set_xticks([])
    ax_b_top.set_xlim(0, 92)
    ax_b_bot.set_xlim(0, 92)
    ax_b_top.set_ylabel(r"$\Delta$Heat (MMBtu)", fontsize=6.8)
    ax_b_bot.set_ylabel(r"$\Delta\mathrm{NO_x}$ (lb)", fontsize=6.8)
    ax_b_bot.set_xlabel(r"Offline age $\tau_{\mathrm{off}}$ (h)", fontsize=6.9)
    ax_b_top.legend(
        frameon=True, facecolor=WHITE, framealpha=0.90, edgecolor="none", fontsize=5.7, loc="upper left"
    )

    fp_1 = cool_cv[
        (cool_cv["profile_row"] == "fold_profile")
        & (cool_cv["transition"] == "all_transitions")
        & (cool_cv["mode_count"] == 1.0)
    ]
    fp_2 = cool_cv[
        (cool_cv["profile_row"] == "fold_profile")
        & (cool_cv["transition"] == "all_transitions")
        & (cool_cv["mode_count"] == 2.0)
    ]
    g1 = fp_1.groupby("tau_slow_h", as_index=False)["cv_rmse_heat_mmbtu"].mean().sort_values("tau_slow_h")
    g2_grid = fp_2.groupby(["tau_slow_h", "tau_fast_h"], as_index=False)["cv_rmse_heat_mmbtu"].mean()
    g2 = g2_grid.groupby("tau_slow_h", as_index=False)["cv_rmse_heat_mmbtu"].min().sort_values("tau_slow_h")
    if not g1.empty:
        ax_b_cv.plot(g1["tau_slow_h"], g1["cv_rmse_heat_mmbtu"], color=FJORD, lw=1.65, label="1-mode")
    if not g2.empty:
        ax_b_cv.plot(
            g2["tau_slow_h"], g2["cv_rmse_heat_mmbtu"], color=OCHRE_DEEP, lw=1.40, ls="--", label="2-mode"
        )
    ax_b_cv.set_xscale("log")
    ax_b_cv.set_xticks([3, 10, 40], ["3", "10", "40"], fontsize=5.4)
    ax_b_cv.tick_params(axis="y", labelsize=5.2)
    ax_b_cv.set_xlabel(r"$\tau_{\mathrm{slow}}$ (h)", fontsize=6.2)
    ax_b_cv.set_title("1-step start CV", fontsize=5.5, fontweight="bold", pad=2)
    if not g1.empty:
        ylo_cv = float(
            min(g1["cv_rmse_heat_mmbtu"].min(), g2["cv_rmse_heat_mmbtu"].min() if not g2.empty else 999.0)
        )
        yhi_cv = float(
            max(g1["cv_rmse_heat_mmbtu"].max(), g2["cv_rmse_heat_mmbtu"].max() if not g2.empty else 0.0)
        )
        span_cv = max(yhi_cv - ylo_cv, 0.12)
        ax_b_cv.set_ylim(ylo_cv - 0.32 * span_cv, yhi_cv + 0.10 * span_cv)
    ax_b_cv.legend(
        frameon=True,
        facecolor=WHITE,
        framealpha=0.92,
        edgecolor="none",
        fontsize=4.8,
        loc="lower right",
        handlelength=1.0,
    )

    n_conf_all = int((pairs["quadrant"] == "co2_savings_nox_penalty").sum())
    n_dual_all = int((pairs["quadrant"] == "dual_win").sum())
    panel_header(
        fig,
        0.030,
        0.458,
        "c",
        r"Joint ($\Delta\mathrm{CO_2}$, $\Delta\mathrm{NO_x}$) iso-density contours (555 pairs)",
        f"Slope-adjusted at identical MWh (median raw offset 88.1 MWh; {n_conf_all} conflict vs {n_dual_all} dual-win)",
    )
    ax_c = fig.add_axes([0.088, 0.088, 0.340, 0.282])
    ax_c_top = fig.add_axes([0.088, 0.374, 0.340, 0.036])
    ax_c_rt = fig.add_axes([0.432, 0.088, 0.034, 0.282])
    style_axis(ax_c, grid="both")

    x_all = pairs["delta_co2_metric_ton"].to_numpy(dtype=float)
    y_all = pairs["delta_nox_lb"].to_numpy(dtype=float)
    ax_c.axhspan(0, 480, xmin=0.0, xmax=235.0 / 355.0, facecolor=ROSE_TINT, alpha=0.80, zorder=0)
    ax_c.axhspan(-400, 0, xmin=0.0, xmax=235.0 / 355.0, facecolor=FJORD_TINT, alpha=0.80, zorder=0)
    ax_c.axhline(0, color=CHARCOAL, lw=0.8, ls="--", zorder=3)
    ax_c.axvline(0, color=CHARCOAL, lw=0.8, ls="--", zorder=3)

    kde2 = gaussian_kde(np.vstack([x_all, y_all]), bw_method=0.28)
    xg, yg = np.meshgrid(np.linspace(-235, 115, 90), np.linspace(-380, 460, 90))
    zg = kde2(np.vstack([xg.ravel(), yg.ravel()])).reshape(xg.shape)
    lvls = np.quantile(zg[zg > zg.max() * 0.04], [0.20, 0.45, 0.70, 0.88, 0.96])
    ax_c.contourf(
        xg, yg, zg, levels=[lvls[0], *lvls[1:], zg.max() * 1.02], cmap=CMAP_FJORD, alpha=0.55, zorder=2
    )
    ax_c.contour(xg, yg, zg, levels=lvls[1:], colors=FJORD_DEEP, linewidths=0.60, alpha=0.72, zorder=3)

    p26 = pairs[pairs["cohort"] == "2026Q1-Q3"]
    ax_c.scatter(
        p26["delta_co2_metric_ton"],
        p26["delta_nox_lb"],
        s=18,
        facecolor=ROSE,
        edgecolor=WHITE,
        lw=0.5,
        zorder=5,
    )
    ax_c.text(
        -228,
        355,
        f"Conflict (n={n_conf_all}; 70.4% in 6\u20138 h)\n\u2212$\\mathrm{{CO_2}}$, +$\\mathrm{{NO_x}}$",
        fontsize=5.9,
        fontweight="bold",
        color=ROSE_DEEP,
        bbox=dict(boxstyle="round,pad=0.12", facecolor=WHITE, alpha=0.86, edgecolor="none"),
    )
    ax_c.text(
        -182,
        -252,
        f"Dual-win (n={n_dual_all})\n\u2212$\\mathrm{{CO_2}}$, \u2212$\\mathrm{{NO_x}}$",
        fontsize=5.9,
        fontweight="bold",
        color=FJORD_DEEP,
        bbox=dict(boxstyle="round,pad=0.12", facecolor=WHITE, alpha=0.94, edgecolor=MIST, lw=0.4),
        zorder=8,
    )
    ax_c.set_xlim(-240, 115)
    ax_c.set_ylim(-390, 470)
    ax_c.set_xlabel(r"Matched $\Delta\mathrm{CO_2}$ ($S - K$, metric tons)", fontsize=7.2)
    ax_c.set_ylabel(r"Matched $\Delta\mathrm{NO_x}$ ($S - K$, lb)", fontsize=7.2)

    xs_m = np.linspace(-240, 115, 160)
    ax_c_top.fill_between(xs_m, 0, gaussian_kde(x_all)(xs_m), facecolor=FJORD_TINT, edgecolor=FJORD, lw=0.85)
    ax_c_top.axvline(0, color=CHARCOAL, lw=0.65, ls="--")
    ax_c_top.set_xlim(-240, 115)
    ax_c_top.set_axis_off()

    ys_m = np.linspace(-390, 470, 160)
    ax_c_rt.fill_betweenx(ys_m, 0, gaussian_kde(y_all)(ys_m), facecolor=ROSE_TINT, edgecolor=ROSE, lw=0.85)
    ax_c_rt.axhline(0, color=CHARCOAL, lw=0.65, ls="--")
    ax_c_rt.set_ylim(-390, 470)
    ax_c_rt.set_axis_off()

    panel_header(
        fig,
        0.515,
        0.458,
        "d",
        "Duration regime stream & high-solar morning conflict",
        "Historical 513-pair transition stream + 6\u20138 h solar-entry & 2026 breakdown",
    )
    ax_d_top = fig.add_axes([0.588, 0.214, 0.374, 0.168])
    ax_d_bot = fig.add_axes([0.588, 0.088, 0.374, 0.092])
    style_axis(ax_d_top, grid="y")
    style_axis(ax_d_bot, grid="x")

    bins_d = [
        (2, 3, "2\u20133 h"),
        (4, 5, "4\u20135 h"),
        (6, 8, "6\u20138 h"),
        (9, 12, "9\u201312 h"),
        (13, 99, "13+ h"),
    ]
    p_hist = pairs[pairs["cohort"] == "historical"]
    xb = np.arange(len(bins_d), dtype=float)
    sh_dual, sh_conf, n_bins = [], [], []
    for d_lo, d_hi, _ in bins_d:
        sb = p_hist[p_hist["duration_h"].between(d_lo, d_hi)]
        nb = max(len(sb), 1)
        n_bins.append(len(sb))
        sh_dual.append(100.0 * (sb["quadrant"] == "dual_win").sum() / nb)
        sh_conf.append(100.0 * (sb["quadrant"] == "co2_savings_nox_penalty").sum() / nb)

    xb_pad = np.array([-0.36, *xb, len(bins_d) - 1 + 0.36])
    dual_pad = np.array([sh_dual[0], *sh_dual, sh_dual[-1]])
    conf_pad = np.array([sh_conf[0], *sh_conf, sh_conf[-1]])
    xf = np.linspace(-0.36, len(bins_d) - 1 + 0.36, 220)
    y_dual = np.interp(xf, xb_pad, dual_pad)
    y_conf = np.interp(xf, xb_pad, conf_pad)

    ax_d_top.fill_between(
        xf, 0, y_dual, facecolor=FJORD, alpha=0.88, edgecolor=WHITE, lw=0.6, label="Dual-win (\u2212C, \u2212N)"
    )
    ax_d_top.fill_between(
        xf,
        y_dual,
        y_dual + y_conf,
        facecolor=ROSE,
        alpha=0.88,
        edgecolor=WHITE,
        lw=0.6,
        label="Conflict (\u2212C, +N)",
    )
    ax_d_top.fill_between(
        xf,
        y_dual + y_conf,
        100.0,
        facecolor=MIST,
        alpha=0.72,
        edgecolor=WHITE,
        lw=0.6,
        label=r"$+\mathrm{CO_2}$ penalty",
    )

    for bi in range(len(bins_d)):
        ax_d_top.axvline(bi, color=WHITE, lw=0.65, alpha=0.7)
        ax_d_top.text(bi, 102.0, f"n={n_bins[bi]}", ha="center", va="bottom", fontsize=5.5, color=MUTE)
        if sh_conf[bi] >= 25:
            ax_d_top.text(
                bi,
                sh_dual[bi] + 0.5 * sh_conf[bi],
                f"{sh_conf[bi]:.0f}%",
                ha="center",
                va="center",
                fontsize=6.1,
                fontweight="bold",
                color=WHITE,
            )
        if sh_dual[bi] >= 18:
            ax_d_top.text(
                bi,
                0.5 * sh_dual[bi],
                f"{sh_dual[bi]:.0f}%",
                ha="center",
                va="center",
                fontsize=5.9,
                fontweight="bold",
                color=WHITE,
            )

    ax_d_top.set_xlim(-0.44, len(bins_d) - 0.56)
    ax_d_top.set_ylim(0, 114)
    ax_d_top.set_xticks(xb, [b[2] for b in bins_d], fontsize=6.6)
    ax_d_top.set_ylabel("Historical share (%)", fontsize=6.9)
    ax_d_top.legend(
        frameon=False,
        fontsize=5.5,
        loc="lower center",
        bbox_to_anchor=(0.50, 1.01),
        ncol=3,
        columnspacing=0.9,
        handlelength=1.1,
        handletextpad=0.35,
    )

    h68 = p_hist[p_hist["duration_h"].between(6, 8)]
    hs_morn = h68[
        (h68.get("entry_period", "") == "morning_06_12") & (h68.get("solar_regime", "") == "S4_ge25pct")
    ]
    all68 = pairs[pairs["duration_h"].between(6, 8)]
    all_hs_morn = all68[
        (all68.get("entry_period", "") == "morning_06_12") & (all68.get("solar_regime", "") == "S4_ge25pct")
    ]
    hs_all_c = (
        100.0 * float((all_hs_morn["quadrant"] == "co2_savings_nox_penalty").mean())
        if len(all_hs_morn)
        else 93.3
    )
    hs_all_d = 100.0 * float((all_hs_morn["quadrant"] == "dual_win").mean()) if len(all_hs_morn) else 0.0
    hs_cnt_s = (
        f"{int((all_hs_morn['quadrant']=='co2_savings_nox_penalty').sum())}/{len(all_hs_morn)}; "
        f"hist. {int((hs_morn['quadrant']=='co2_savings_nox_penalty').sum())}/{len(hs_morn)}"
    )

    sub_rows = [
        (
            "All 555 pairs",
            100.0 * (pairs["quadrant"] == "co2_savings_nox_penalty").mean(),
            100.0 * (pairs["quadrant"] == "dual_win").mean(),
            f"{int((pairs['quadrant']=='co2_savings_nox_penalty').sum())}/{len(pairs)}",
        ),
        (
            "6–8 h (all 213)",
            100.0 * (all68["quadrant"] == "co2_savings_nox_penalty").mean(),
            100.0 * (all68["quadrant"] == "dual_win").mean(),
            f"{int((all68['quadrant']=='co2_savings_nox_penalty').sum())}/{len(all68)}",
        ),
        ("6–8 h (≥25% solar)", hs_all_c, hs_all_d, hs_cnt_s),
    ]
    ys_sub = np.arange(len(sub_rows))
    for yi, (_, c_pct, d_pct, cnt_s) in enumerate(sub_rows):
        o_pct = max(0.0, 100.0 - c_pct - d_pct)
        ax_d_bot.barh(yi, c_pct, height=0.58, color=ROSE_DEEP if yi == 2 else ROSE, edgecolor=WHITE, lw=0.4)
        ax_d_bot.barh(yi, d_pct, left=c_pct, height=0.58, color=FJORD, edgecolor=WHITE, lw=0.4)
        ax_d_bot.barh(yi, o_pct, left=c_pct + d_pct, height=0.58, color=MIST, edgecolor=WHITE, lw=0.4)
        ax_d_bot.text(
            min(c_pct - 2.0, 91.5) if c_pct > 35 else c_pct + 2.0,
            yi,
            f"{c_pct:.1f}% ({cnt_s})",
            va="center",
            ha="right" if c_pct > 35 else "left",
            fontsize=5.10 if yi == 2 else 5.65,
            fontweight="bold",
            color=WHITE if c_pct > 35 else CHARCOAL,
        )
    ax_d_bot.set_yticks(ys_sub, [r[0] for r in sub_rows], fontsize=6.0)
    ax_d_bot.set_xlim(0, 104)
    ax_d_bot.set_xlabel("Conflict (rose) vs dual-win (blue) share (%)", fontsize=6.8)
    ax_d_bot.spines["top"].set_visible(False)
    ax_d_bot.spines["right"].set_visible(False)

    return save_figure(fig, fig_dir / "fig3_transition_memory_and_quadrants")


def _draw_turbine_trapezoid(
    ax: plt.Axes,
    x0: float,
    y0: float,
    w: float,
    h: float,
    left_h_frac: float,
    right_h_frac: float,
    fc: str,
    ec: str,
    lw: float = 0.9,
    zorder: int = 4,
) -> None:
    yc = y0 + 0.5 * h
    hl = 0.5 * h * left_h_frac
    hr = 0.5 * h * right_h_frac
    pts = np.array([[x0, yc - hl], [x0 + w, yc - hr], [x0 + w, yc + hr], [x0, yc + hl]])
    ax.add_patch(Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, lw=lw, zorder=zorder))


def fig4(data_dir: Path, fig_dir: Path) -> list[Path]:
    """Show steady heat-input curves and dual-header load-sharing regimes."""
    mp = load_table(data_dir, "fig4_multipath_crossover")
    surf = load_table(data_dir, "fig4_continuous_load_sharing_surface")
    par_f = load_table(data_dir, "fig6_same_service_pareto_milp")
    max_orth = max_qr_orthogonality(load_qr_diagnostics(data_dir))

    p_int = (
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
    du_z = 100.0 * float(p_int.loc["dual_block", "changed_windows"]) / float(p_int.loc["dual_block", "windows"])
    sg_z = (
        100.0
        * float(p_int.loc["single_block", "changed_windows"])
        / float(p_int.loc["single_block", "windows"])
    )

    fig = create_figure(
        "Structure-preserving EquivGrey-Net physics, micro-load convexity, and load-sharing regimes",
        "958 conditional load sweeps, zero-import commitment phase maps & continuous dual-header allocation",
        width=7.48,
        height=7.75,
    )

    panel_header(
        fig,
        0.030,
        0.898,
        "a",
        r"Dual-header $\mathcal{S}_2$ consolidation physics and structure-preserving EquivGrey-Net",
        "Conditional steady Willans convexity, Jacobian-orthogonal residual feature basis & single-header lock",
    )
    ax_a = fig.add_axes([0.028, 0.585, 0.944, 0.268])
    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(0, 46)
    ax_a.set_axis_off()

    ax_a.add_patch(
        FancyBboxPatch(
            (0.5, 0.8),
            64.2,
            44.2,
            boxstyle="round,pad=0.2,rounding_size=1.3",
            facecolor=SURFACE,
            edgecolor=MIST,
            lw=0.8,
            zorder=1,
        )
    )
    ax_a.text(
        2.0,
        43.5,
        r"Dual-Header $2\times(2\times 1)$ $\mathcal{S}_2$-Equivariant Graph",
        fontsize=6.4,
        fontweight="bold",
        color=CHARCOAL,
        va="top",
    )

    for bi, (by, b_title, col_main, col_fill, gt_states, st_lbl, note_txt) in enumerate(
        [
            (
                22.6,
                "Header A  (Consolidated 2+0 active)",
                FJORD_DEEP,
                FJORD_TINT,
                [True, True],
                "ST-A\nfull adm.",
                "2 GTs near sweet spot;\nsingle ST avoids split loss",
            ),
            (
                2.4,
                "Header B  (Banked 0 or Warm 1+1 shield)",
                ROSE,
                ROSE_TINT,
                [True, False],
                "ST-B\nbanked/warm",
                "2+0 saves 0.172 MMBtu/MWh;\n1+1 keeps HRSG/SCR hot",
            ),
        ]
    ):
        ax_a.add_patch(
            FancyBboxPatch(
                (1.8, by),
                61.4,
                17.6,
                boxstyle="round,pad=0.1,rounding_size=1.0",
                facecolor=WHITE,
                edgecolor=col_main if bi == 0 else ROSE_MID,
                lw=0.85,
                zorder=2,
            )
        )
        ax_a.text(
            3.0,
            by + 16.4,
            b_title,
            fontsize=5.9,
            fontweight="bold",
            color=FJORD_DEEP if bi == 0 else ROSE_DEEP,
            va="top",
        )

        for gi, g_on in enumerate(gt_states):
            gy = by + (8.4 if gi == 0 else 2.6)
            fc_g = (FJORD if bi == 0 else ROSE) if g_on else SURFACE
            ec_g = (FJORD_DEEP if bi == 0 else ROSE_DEEP) if g_on else MIST
            _draw_turbine_trapezoid(ax_a, 3.2, gy, 7.2, 4.3, 0.58, 0.96, fc=fc_g, ec=ec_g, lw=0.85, zorder=4)
            ax_a.text(
                6.8,
                gy + 2.15,
                f"GT{bi*2+gi+1}",
                ha="center",
                va="center",
                fontsize=5.3,
                fontweight="bold",
                color=WHITE if g_on else MUTE,
                zorder=5,
            )
            ax_a.plot(
                [10.4, 14.4],
                [gy + 2.15, gy + 2.15],
                color=ec_g,
                lw=1.2 if g_on else 0.7,
                ls="-" if g_on else "--",
                zorder=3,
            )

        ax_a.add_patch(
            FancyBboxPatch(
                (14.4, by + 2.8),
                18.0,
                9.8,
                boxstyle="round,pad=0.05,rounding_size=0.6",
                facecolor=col_fill,
                edgecolor=col_main,
                lw=0.8,
                zorder=3,
            )
        )
        ax_a.add_patch(
            Rectangle(
                (15.4, by + 3.5), 1.5, 8.4, facecolor=ROSE_MID if bi == 0 else MIST, edgecolor="none", zorder=4
            )
        )
        for tx in (18.6, 20.1, 21.6):
            ax_a.plot([tx, tx], [by + 3.7, by + 11.7], color=col_main, lw=0.75, zorder=4)
        ax_a.add_patch(
            Rectangle(
                (23.4, by + 3.5),
                3.0,
                8.4,
                facecolor=tint(col_main, 0.32),
                edgecolor=col_main,
                lw=0.65,
                hatch="///",
                zorder=4,
            )
        )
        ax_a.text(
            16.1,
            by + 0.7,
            "DB",
            ha="center",
            va="bottom",
            fontsize=4.9,
            fontweight="bold",
            color=ROSE_DEEP if bi == 0 else MUTE,
        )
        ax_a.text(
            24.9, by + 0.7, "SCR", ha="center", va="bottom", fontsize=4.9, fontweight="bold", color=col_main
        )
        ax_a.text(
            27.6,
            by + 7.7,
            r"$z_{\mathrm{fast}}$" + "\n" + r"$z_{\mathrm{slow}}$",
            ha="left",
            va="center",
            fontsize=5.3,
            color=CHARCOAL,
            zorder=5,
        )

        ax_a.plot(
            [32.4, 38.0],
            [by + 7.7, by + 7.7],
            color=col_main,
            lw=1.55 if bi == 0 else 1.1,
            ls="-" if bi == 0 else "-.",
            zorder=3,
        )
        _draw_turbine_trapezoid(
            ax_a,
            38.0,
            by + 4.1,
            8.4,
            7.2,
            0.52,
            1.0,
            fc=FJORD if bi == 0 else tint(ROSE, 0.28),
            ec=FJORD_DEEP if bi == 0 else ROSE,
            lw=0.9,
            zorder=4,
        )
        ax_a.text(
            42.4,
            by + 7.7,
            st_lbl,
            ha="center",
            va="center",
            fontsize=5.0,
            fontweight="bold",
            color=WHITE if bi == 0 else ROSE_DEEP,
            zorder=5,
        )
        ax_a.text(47.6, by + 7.7, note_txt, ha="left", va="center", fontsize=5.15, color=CHARCOAL)

    ax_a.add_patch(
        FancyBboxPatch(
            (66.2, 23.2),
            33.2,
            21.8,
            boxstyle="round,pad=0.2,rounding_size=1.2",
            facecolor=FJORD_TINT,
            edgecolor=FJORD_MID,
            lw=0.85,
            zorder=1,
        )
    )
    ax_a.text(
        67.6,
        43.4,
        "Structure-Preserving EquivGrey-Net",
        fontsize=6.3,
        fontweight="bold",
        color=FJORD_DEEP,
        va="top",
    )
    orth_ceil_mant = np.ceil(max_orth * 1e14) / 100.0
    ax_a.text(
        67.6,
        32.3,
        r"$\bullet$ Conditional Steady Willans Head:" + "\n"
        r"   $\partial_u H > 0,\ \partial_{uu} H \geq 0$  (958 sweeps)" + "\n"
        r"$\bullet$ Orthogonal Residual Basis + Bounded $\tanh$:" + "\n"
        f"   $\\|J_{{\\mathrm{{phys}}}}^\\top W Z_\\perp\\|_\\infty \\leq {orth_ceil_mant:.2f}\\times 10^{{-12}}$\n"
        r"$\bullet$ Causal Roll 30-d + Group Conformal",
        ha="left",
        va="center",
        fontsize=5.05,
        color=CHARCOAL,
    )

    ax_a.add_patch(
        FancyBboxPatch(
            (66.2, 0.8),
            33.2,
            20.8,
            boxstyle="round,pad=0.2,rounding_size=1.2",
            facecolor=ROSE_TINT,
            edgecolor=ROSE_MID,
            lw=0.85,
            zorder=1,
        )
    )
    ax_a.text(
        67.6,
        20.2,
        r"Single-Header $2\times 1$ / $3\times 1$ Constraint",
        fontsize=6.3,
        fontweight="bold",
        color=ROSE_DEEP,
        va="top",
    )
    draw_manifold_glyph(ax_a, 71.2, 10.2, [(1, 2)], w=6.4, h=10.4, active_color=ROSE)
    ax_a.text(
        75.6,
        10.2,
        "Shared HRSG→ST manifold:\n"
        "• No 2+0 header consolidation\n"
        "• Shared ST stays throttled\n"
        rf"• 0-import Min-$\mathrm{{NO_x}}$: {sg_z:.1f}%"
        "\n"
        f"  (vs {du_z:.1f}% dual, {du_z / sg_z:.2f}×)",
        ha="left",
        va="center",
        fontsize=5.08,
        color=CHARCOAL,
    )

    panel_header(
        fig,
        0.030,
        0.548,
        "b",
        "Micro-load monotonicity & commitment phase maps",
        r"Conditional $\partial H/\partial u > 0$ (958 sweeps) & onsite phase regimes",
    )
    ax_b_m1 = fig.add_axes([0.062, 0.340, 0.138, 0.136])
    ax_b_m2 = fig.add_axes([0.062, 0.150, 0.138, 0.136])
    style_axis(ax_b_m1, grid="both")
    style_axis(ax_b_m2, grid="both")

    sweep = load_table(data_dir, "fig4_steady_sweep_plant10682")
    u_grid = sweep["load_fraction"].to_numpy() * 100.0
    h_pred = sweep["heat_mmbtu_per_h"].to_numpy()
    uf_mask = sweep["unfired"].to_numpy(dtype=bool)
    dh_du = np.diff(h_pred) / np.diff(u_grid / 100.0)
    u_mid = 0.5 * (u_grid[:-1] + u_grid[1:])

    if (~uf_mask).any():
        u_hinge = float(u_grid[~uf_mask][0])
        ax_b_m1.axvspan(u_hinge, 110, facecolor=ROSE_TINT, alpha=0.85, zorder=0)
        ax_b_m2.axvspan(u_hinge, 110, facecolor=ROSE_TINT, alpha=0.85, zorder=0)
        ax_b_m1.axvline(u_hinge, color=ROSE, lw=0.8, ls=":")
        ax_b_m2.axvline(u_hinge, color=ROSE, lw=0.8, ls=":")

    ax_b_m1.plot(u_grid, h_pred / 1000.0, color=FJORD_DEEP, lw=1.75)
    ax_b_m1.set_xlim(35, 110)
    ax_b_m1.set_xticks([])
    ax_b_m1.set_ylabel("Heat ($10^3$ MMBtu/h)", fontsize=5.8)
    ax_b_m1.set_title("Plant 10682 $H(u)$", fontsize=5.9, fontweight="bold", pad=2.5)

    ax_b_m2.axhline(0.0, color=ROSE_DEEP, lw=0.75, ls="--")
    ax_b_m2.fill_between(u_mid, 0, dh_du / 1000.0, facecolor=tint(FJORD, 0.25), edgecolor="none")
    ax_b_m2.plot(u_mid, dh_du / 1000.0, color=FJORD, lw=1.65)
    ax_b_m2.text(
        38,
        float(dh_du.max() / 1000.0) * 0.78,
        "958/958\nmonotone",
        fontsize=5.1,
        fontweight="bold",
        color=FJORD_DEEP,
        bbox=dict(boxstyle="round,pad=0.08", facecolor=WHITE, alpha=0.85, edgecolor="none"),
    )
    ax_b_m2.set_xlim(35, 110)
    ax_b_m2.set_ylim(0, float(dh_du.max() / 1000.0) * 1.18)
    ax_b_m2.set_xticks([40, 75, 110], ["40", "75", "110"], fontsize=5.5)
    ax_b_m2.set_xlabel("Load $u$ (%)", fontsize=6.1)
    ax_b_m2.set_ylabel(r"$\partial H/\partial u$ ($10^3$)", fontsize=5.8)

    sel = mp[mp["selected"]].copy()

    def _act_code(act: str) -> int:
        a = str(act)
        if a.startswith("Hold"):
            return 0
        if a in ("Via 1+2", "Via 2+0", "Via 0+2", "Via 0+1"):
            return 1
        if a in ("Via 2+1", "Via 1+0"):
            return 2
        if "1+1" in a:
            return 3
        return 4

    cmap_phase = ListedColormap([tint(SLATE, 0.22), FJORD_DEEP, FJORD_MID, OCHRE, ROSE_DEEP])
    p_short = ["0", "2.5k", "5k", "10k", "15k", "25k", "40k", "MinN"]
    durs = sorted(sel["duration_h"].unique())

    phase_specs = [
        (
            "2+2",
            "self_reserve",
            "deeper_feasible_hold",
            "Dual 2+2 (self-reserve)",
            [0.268, 0.340, 0.208, 0.136],
        ),
        (
            "2+1",
            "system_reserve",
            "below_hold_mol",
            r"Dual 2+1 ($D<\mathrm{MOL}$)",
            [0.266, 0.150, 0.098, 0.136],
        ),
        (
            "2x1",
            "system_reserve",
            "deeper_feasible_hold",
            r"Single $2\times 1$ (1 hdr)",
            [0.380, 0.150, 0.098, 0.136],
        ),
    ]
    for idx_s, (topo_k, res_k, prof_k, ttl_s, rect_s) in enumerate(phase_specs):
        ax_p = fig.add_axes(rect_s)
        sub_p = sel[
            (sel["topology"] == topo_k) & (sel["reserve_boundary"] == res_k) & (sel["demand_profile"] == prof_k)
        ]
        if sub_p.empty:
            sub_p = sel[sel["topology"] == topo_k]
        mat = np.zeros((len(POL_SEQ), len(durs)), dtype=float)
        win_names: dict[int, str] = {}
        for pi, pk in enumerate(POL_SEQ):
            for di, dv in enumerate(durs):
                r_m = sub_p[(sub_p["policy"] == pk) & (sub_p["duration_h"] == dv)]
                if not r_m.empty:
                    w_a = str(r_m["action"].iloc[0])
                    c_i = _act_code(w_a)
                    mat[pi, di] = c_i
                    win_names[c_i] = w_a
        ax_p.imshow(
            mat, origin="lower", aspect="auto", cmap=cmap_phase, vmin=-0.5, vmax=4.5, interpolation="nearest"
        )
        for di in range(1, len(durs)):
            ax_p.axvline(di - 0.5, color=WHITE, lw=0.40, alpha=0.55)
        for pi in range(1, len(POL_SEQ)):
            ax_p.axhline(pi - 0.5, color=WHITE, lw=0.40, alpha=0.55)
        for c_i, raw_nm in sorted(win_names.items()):
            ys_c, xs_c = np.where(mat == c_i)
            if len(xs_c) >= 4:
                xc_m, yc_m = float(np.median(xs_c)), float(np.median(ys_c))
                lbl_clean = raw_nm.replace("Turndown to ", "Turn\u2192").replace("Hold ", "Hold\n")
                txt_col = CHARCOAL if c_i == 0 else WHITE
                ax_p.text(
                    xc_m,
                    yc_m,
                    lbl_clean,
                    ha="center",
                    va="center",
                    fontsize=4.9,
                    fontweight="bold",
                    color=txt_col,
                    bbox=dict(
                        boxstyle="round,pad=0.06",
                        facecolor=WHITE if c_i == 0 else "none",
                        alpha=0.78 if c_i == 0 else 0.0,
                        edgecolor="none",
                    ),
                )
        ax_p.set_title(ttl_s, fontsize=5.6, fontweight="bold", pad=2.2, color=CHARCOAL)
        yt_i = [0, 2, 4, 6, 7]
        if idx_s in (0, 1):
            ax_p.set_yticks(yt_i, [p_short[i] for i in yt_i], fontsize=5.1)
            if idx_s == 0:
                ax_p.set_ylabel(r"$\mathrm{NO_x}$ USD/sh.t", fontsize=5.6)
        else:
            ax_p.set_yticks(yt_i, [])
        xt_i = [0, len(durs) // 2, len(durs) - 1]
        if idx_s >= 1:
            ax_p.set_xticks(xt_i, [str(int(durs[i])) for i in xt_i], fontsize=5.2)
            ax_p.set_xlabel("$d$ (h)", fontsize=5.8)
        else:
            ax_p.set_xticks([0, 2, 4, 6, 8, 10][: len(durs)], [])
        for sp in ax_p.spines.values():
            sp.set_color(SLATE)
            sp.set_linewidth(0.55)

    ax_pleg = fig.add_axes([0.042, 0.062, 0.448, 0.036])
    ax_pleg.set_xlim(0, 1)
    ax_pleg.set_ylim(0, 1)
    ax_pleg.set_axis_off()
    for lx, fc_l, lbl_l in [
        (0.00, tint(SLATE, 0.22), "Hold"),
        (0.14, FJORD_DEEP, "2+0 / 1+2"),
        (0.37, FJORD_MID, "2+1 / 1+0"),
        (0.60, OCHRE, "Warm 1+1"),
        (0.82, ROSE_DEEP, "1-hdr turn"),
    ]:
        ax_pleg.add_patch(Rectangle((lx, 0.24), 0.026, 0.52, facecolor=fc_l, edgecolor=SLATE, lw=0.45))
        ax_pleg.text(lx + 0.032, 0.50, lbl_l, va="center", fontsize=5.2, color=CHARCOAL)

    panel_header(
        fig,
        0.518,
        0.548,
        "c",
        r"Asymmetric dual-header crossover across $\mathrm{NO_x}$ shadow price",
        "Continuous EquivGrey-Net priced cost difference vs Hold across [0, 40k] USD/short ton",
    )
    ax_c = fig.add_axes([0.578, 0.365, 0.386, 0.122])
    style_axis(ax_c, grid="both")

    c_base = mp[
        (mp["model"] == "EquivGrey-Net")
        & (mp["topology"].isin(["2+1", "2+2"]))
        & (mp["policy"] == "Fuel-Min")
        & mp["feasible"]
    ].copy()
    best_pair = None
    best_score = -1.0
    px_grid = np.linspace(0.0, 40.0, 200)
    for (tp_k, rb_k, dp_k, dh_k), grp in c_base.groupby(
        ["topology", "reserve_boundary", "demand_profile", "duration_h"]
    ):
        h_rows = grp[grp["action"].str.startswith("Hold")]
        if h_rows.empty:
            continue
        h_heat = float(h_rows["heat_mmbtu"].iloc[0])
        h_nox = float(h_rows["afternoon_nox_lb"].iloc[0])
        cand = grp[~grp["action"].str.startswith("Hold")].copy()
        if len(cand) >= 2:
            cand = cand.sort_values("heat_mmbtu")
            r1 = cand.iloc[0]
            cleaner = cand[cand["afternoon_nox_lb"] < float(r1["afternoon_nox_lb"]) - 15.0]
            if not cleaner.empty:
                r2 = cleaner.sort_values("afternoon_nox_lb").iloc[0]
                dh1 = 4.50 * (float(r1["heat_mmbtu"]) - h_heat)
                dn1 = float(r1["afternoon_nox_lb"]) - h_nox
                dh2 = 4.50 * (float(r2["heat_mmbtu"]) - h_heat)
                dn2 = float(r2["afternoon_nox_lb"]) - h_nox
                if dn1 > dn2 + 15.0:
                    p_star_k = (dh2 - dh1) / ((dn1 - dn2) / 2.0)
                    if 10.0 <= p_star_k <= 26.0:
                        score = (dn1 - dn2) - abs(p_star_k - 15.0)
                        if score > best_score:
                            best_score = score
                            best_pair = (tp_k, int(dh_k), r1, r2, h_heat, h_nox, p_star_k)

    if best_pair is not None:
        tp_k, dh_k, r1, r2, h_heat, h_nox, p_star_k = best_pair
        y1 = (
            4.50 * (float(r1["heat_mmbtu"]) - h_heat)
            + (px_grid * 1000.0 / 2000.0) * (float(r1["afternoon_nox_lb"]) - h_nox)
        ) / 1000.0
        y2 = (
            4.50 * (float(r2["heat_mmbtu"]) - h_heat)
            + (px_grid * 1000.0 / 2000.0) * (float(r2["afternoon_nox_lb"]) - h_nox)
        ) / 1000.0
        ax_c.plot(
            px_grid,
            y1,
            color=ROSE,
            lw=1.80,
            ls="--",
            label=f"{r1['action']} ({float(r1['afternoon_nox_lb']):.0f} lb)",
        )
        ax_c.plot(
            px_grid,
            y2,
            color=FJORD_DEEP,
            lw=1.90,
            label=f"{r2['action']} ({float(r2['afternoon_nox_lb']):.0f} lb)",
        )
        ax_c.fill_between(px_grid, y1, y2, where=(y1 <= y2), interpolate=True, facecolor=tint(ROSE, 0.22))
        ax_c.fill_between(px_grid, y1, y2, where=(y2 <= y1), interpolate=True, facecolor=tint(FJORD, 0.24))
        y_star = float(np.interp(p_star_k, px_grid, y1))
        ax_c.axvline(p_star_k, color=OCHRE_DEEP, lw=0.95, ls=":")
        ax_c.scatter([p_star_k], [y_star], s=28, facecolor=OCHRE, edgecolor=CHARCOAL, lw=0.65, zorder=6)
        ax_c.annotate(
            f"Dual {tp_k} ($d={dh_k}$ h)\nswitch USD {p_star_k:.1f}k/sh.t",
            xy=(p_star_k, y_star),
            xycoords="data",
            xytext=(0.04, 0.66),
            textcoords="axes fraction",
            fontsize=5.2,
            fontweight="bold",
            color=CHARCOAL,
            bbox=dict(boxstyle="round,pad=0.12", facecolor=WHITE, alpha=0.94, edgecolor=OCHRE_DEEP, lw=0.45),
            arrowprops=dict(arrowstyle="->", color=OCHRE_DEEP, lw=0.70),
        )

    ax_c.set_xlim(0, 40)
    ax_c.set_xlabel(r"Afternoon $\mathrm{NO_x}$ shadow price ($\mathrm{USD\,10^3}$ / short ton)", fontsize=6.4)
    ax_c.set_ylabel(r"$\Delta$Cost vs Hold (kUSD)", fontsize=6.4)
    ax_c.legend(frameon=True, facecolor=WHITE, framealpha=0.90, edgecolor="none", fontsize=5.3, loc="best")

    panel_header(
        fig,
        0.518,
        0.296,
        "d",
        "Continuous EquivGrey-Net asymmetric load-sharing surface",
        "Dual 2+1 (Plant 3): USD 5k/short ton optimal block allocation vs naive 2:1 proportional split",
    )
    ax_d1 = fig.add_axes([0.578, 0.156, 0.386, 0.084])
    ax_d2 = fig.add_axes([0.578, 0.062, 0.386, 0.076])
    style_axis(ax_d1, grid="both")
    style_axis(ax_d2, grid="both")

    s21_raw = surf[(surf["topology"] == "2+1") & (surf["reserve_boundary"] == "system_reserve")].copy()
    if s21_raw.empty:
        s21_raw = surf[surf["topology"] == "2+1"].copy()
    s21_raw["obj_5k"] = 4.50 * s21_raw["heat_mmbtu_per_h"] + 2.50 * s21_raw["nox_lb_per_h"]
    s21 = s21_raw.loc[s21_raw.groupby("demand_mw")["obj_5k"].idxmin()].sort_values("demand_mw")

    dmw = s21["demand_mw"].to_numpy()
    ga_opt = s21["block_a_mw"].to_numpy()
    gb_opt = s21["block_b_mw"].to_numpy()
    ga_prp = (2.0 / 3.0) * dmw

    ax_d1.fill_between(dmw, ga_prp, ga_opt, facecolor=tint(FJORD, 0.18), edgecolor="none")
    ax_d1.plot(dmw, ga_opt, color=FJORD_DEEP, lw=1.85, label=r"Optimal $G_A^*$ (2-GT)")
    ax_d1.plot(dmw, gb_opt, color=FJORD_MID, lw=1.55, label=r"Optimal $G_B^*$ (1-GT)")
    ax_d1.plot(dmw, ga_prp, color=ROSE, lw=1.25, ls="--", label=r"Proportional $\frac{2}{3}D$")
    ax_d1.set_xticks([])
    ax_d1.set_ylabel("Block MW", fontsize=6.4)
    ax_d1.legend(
        frameon=False,
        fontsize=5.3,
        loc="lower center",
        bbox_to_anchor=(0.50, 1.01),
        ncol=3,
        columnspacing=0.7,
        handlelength=1.2,
    )

    co2_r = s21["co2_metric_ton_per_h"].to_numpy() / np.maximum(dmw, 1.0)
    nox_h = s21["nox_lb_per_h"].to_numpy()
    ax_d2.plot(dmw, co2_r * 1000.0, color=FJORD_DEEP, lw=1.70, label=r"$\mathrm{CO_2}$ rate (kg/MWh)")
    ax_d2_r = ax_d2.twinx()
    ax_d2_r.spines["top"].set_visible(False)
    ax_d2_r.spines["right"].set_color(ROSE)
    ax_d2_r.spines["right"].set_linewidth(0.55)
    ax_d2_r.tick_params(axis="y", labelsize=5.6, colors=ROSE_DEEP)
    ax_d2_r.plot(dmw, nox_h, color=ROSE, lw=1.45, ls="--", label=r"$\mathrm{NO_x}$ (lb/h)")
    ax_d2_r.set_ylabel(r"$\mathrm{NO_x}$ (lb/h)", fontsize=5.9, color=ROSE_DEEP)
    ax_d2.set_xlabel("Facility total output $D$ (MW)", fontsize=6.5)
    ax_d2.set_ylabel(r"kg $\mathrm{CO_2}$/MWh", fontsize=6.0, color=FJORD_DEEP)

    return save_figure(fig, fig_dir / "fig4_dualblock_multipath_crossover")


def fig5(data_dir: Path, fig_dir: Path) -> list[Path]:
    """Compare forecast errors and decision regret across operators."""
    fb = matched_forecasts(load_table(data_dir, "fig5_prospective_benchmark"))
    fd = matched_forecasts(load_table(data_dir, "fig5_decision_regret"))
    donor = load_table(data_dir, "fig5_donor_support_shrinkage")
    par = load_table(data_dir, "fig5_parent_level_adaptation_32")

    fig = create_figure(
        "Causal 30-day readout adaptation and structure-preserving generalization to unseen operators",
        "Evaluation across 20 unseen parent utilities (2025 & 2026Q1–Q3; hyperparameters fixed on 2022–2024 CV; rolling 30-day benchmarks)",
        width=7.48,
        height=7.85,
    )

    panel_header(
        fig,
        0.030,
        0.898,
        "a",
        "Multi-model causal adaptation across 20 unseen operators",
        "Matched complete trajectories (7,431 in 2025; 5,409 in 2026Q1\u2013Q3): Zero-shot \u2192 Jan 30-d \u2192 Roll 30-d",
    )
    ax_a1 = fig.add_axes([0.118, 0.585, 0.365, 0.255])
    ax_a2 = fig.add_axes([0.585, 0.585, 0.378, 0.255])
    style_axis(ax_a1, grid="x")
    style_axis(ax_a2, grid="x")

    mdls_a = [
        ("iso_msg_uc", "ISO MSG-UC"),
        ("catboost", "CatBoost"),
        ("config_graph_spline", "CG-Spline"),
        ("equiv_grey_net", "EquivGrey-Net"),
    ]
    sub_25 = fb[
        (fb["cohort"] == "2025 unseen")
        & (fb["season_filter"] == "all")
        & (fb["scope"] == "Complete trajectories")
    ]
    sub_26 = fb[
        (fb["cohort"] == "2026Q1–Q3 unseen")
        & (fb["season_filter"] == "all")
        & (fb["scope"] == "Complete trajectories")
    ]

    ya = np.arange(len(mdls_a))
    modes_a = [
        ("zero_shot", -0.22, tint(SLATE, 0.35), SLATE, "Zero-shot (matched)"),
        ("january_30_day", 0.00, ROSE_BLUSH, ROSE, "Winter Jan 30-d"),
        ("rolling_30_day", +0.22, FJORD, FJORD_DEEP, "Causal Roll 30-d"),
    ]
    v26_c = [
        float(
            sub_26[(sub_26["adaptation_mode"] == "rolling_30_day") & (sub_26["model_name"] == mk)][
                "hour_rmse_co2_metric_ton"
            ].iloc[0]
        )
        for mk, _ in mdls_a
    ]
    v26_n = [
        float(
            sub_26[(sub_26["adaptation_mode"] == "rolling_30_day") & (sub_26["model_name"] == mk)][
                "hour_rmse_nox_lb"
            ].iloc[0]
        )
        for mk, _ in mdls_a
    ]

    for m_code, dy, fc_m, ec_m, lbl_m in modes_a:
        v_co2, v_nox = [], []
        for mk, _ in mdls_a:
            r25 = sub_25[(sub_25["adaptation_mode"] == m_code) & (sub_25["model_name"] == mk)]
            v_co2.append(float(r25["hour_rmse_co2_metric_ton"].iloc[0]) if not r25.empty else np.nan)
            v_nox.append(float(r25["hour_rmse_nox_lb"].iloc[0]) if not r25.empty else np.nan)
        ax_a1.barh(ya + dy, v_co2, height=0.20, facecolor=fc_m, edgecolor=ec_m, lw=0.65, label=lbl_m)
        ax_a2.barh(ya + dy, v_nox, height=0.20, facecolor=fc_m, edgecolor=ec_m, lw=0.65, label=lbl_m)
        if m_code == "rolling_30_day":
            for yi, vc, vn in zip(ya, v_co2, v_nox):
                if np.isfinite(vc):
                    ax_a1.text(
                        max(vc, v26_c[yi]) + 0.35,
                        yi + dy,
                        f"{vc:.2f}",
                        va="center",
                        fontsize=5.4,
                        fontweight="bold" if yi == 3 else "normal",
                        color=FJORD_DEEP if yi == 3 else CHARCOAL,
                    )
                if np.isfinite(vn):
                    ax_a2.text(
                        vn - 1.3,
                        yi + dy,
                        f"{vn:.2f}",
                        va="center",
                        ha="right",
                        fontsize=4.95,
                        fontweight="bold",
                        color=WHITE,
                        zorder=7,
                    )

    ax_a1.scatter(
        v26_c,
        ya + 0.22,
        s=22,
        marker="D",
        facecolor=OCHRE,
        edgecolor=CHARCOAL,
        lw=0.55,
        zorder=6,
        label="2026 Roll 30-d",
    )
    ax_a2.scatter(v26_n, ya + 0.22, s=22, marker="D", facecolor=OCHRE, edgecolor=CHARCOAL, lw=0.55, zorder=6)

    ax_a1.set_yticks(ya, [m[1] for m in mdls_a], fontsize=6.2, fontweight="bold")
    ax_a2.set_yticks(ya, [m[1] for m in mdls_a], fontsize=6.2, fontweight="bold")
    ax_a1.set_xlim(0, 19.0)
    ax_a2.set_xlim(0, 142.0)
    ax_a1.set_xlabel(r"Unseen hourly $\mathrm{CO_2}$ RMSE (t / h)", fontsize=6.6)
    ax_a2.set_xlabel(r"Unseen hourly $\mathrm{NO_x}$ RMSE (lb / h)", fontsize=6.6)
    ax_a1.legend(
        frameon=False, fontsize=5.2, loc="lower center", bbox_to_anchor=(1.12, 1.02), ncol=4, columnspacing=0.8
    )

    panel_header(
        fig,
        0.030,
        0.528,
        "b",
        "Operator-by-operator unseen utility adaptation & EquivGrey-Net gain (20 utilities)",
        "Signed % hourly RMSE change (Blue = lower error): Roll 30-d vs zero-shot & EquivGrey-Net vs Spline",
    )
    ax_b = fig.add_axes([0.140, 0.292, 0.730, 0.182])

    p_eq = par[
        (par["season_filter"] == "all")
        & (par["model_name"] == "equiv_grey_net")
        & (par["scope"] == "Complete trajectories")
        & par["zero_shot_matched_hour_rmse_co2_metric_ton"].notna()
    ]
    p_sp = par[
        (par["season_filter"] == "all")
        & (par["model_name"] == "config_graph_spline")
        & (par["scope"] == "Complete trajectories")
        & par["zero_shot_matched_hour_rmse_co2_metric_ton"].notna()
    ]
    eq25 = p_eq[p_eq["cohort"] == "2025 unseen"].set_index("parent_id")
    eq26 = p_eq[p_eq["cohort"] == "2026Q1–Q3 unseen"].set_index("parent_id")
    sp25 = p_sp[p_sp["cohort"] == "2025 unseen"].set_index("parent_id")
    sp26 = p_sp[p_sp["cohort"] == "2026Q1–Q3 unseen"].set_index("parent_id")

    u_ids = sorted(
        set(eq25.index) | set(eq26.index),
        key=lambda u: (
            float(
                eq25.loc[u, "rolling_30_day_hour_rmse_co2_metric_ton"]
                / eq25.loc[u, "zero_shot_matched_hour_rmse_co2_metric_ton"]
            )
            if u in eq25.index
            else 1.0
        ),
    )

    row_specs = [
        (
            eq25,
            eq25,
            "rolling_30_day_hour_rmse_co2_metric_ton",
            "zero_shot_matched_hour_rmse_co2_metric_ton",
            r"2025 Roll vs ZS $\mathrm{CO_2}$",
        ),
        (
            eq26,
            eq26,
            "rolling_30_day_hour_rmse_co2_metric_ton",
            "zero_shot_matched_hour_rmse_co2_metric_ton",
            r"2026 Roll vs ZS $\mathrm{CO_2}$",
        ),
        (
            eq25,
            sp25,
            "rolling_30_day_hour_rmse_co2_metric_ton",
            "rolling_30_day_hour_rmse_co2_metric_ton",
            r"2025 Net vs Spline $\mathrm{CO_2}$",
        ),
        (
            eq26,
            sp26,
            "rolling_30_day_hour_rmse_co2_metric_ton",
            "rolling_30_day_hour_rmse_co2_metric_ton",
            r"2026 Net vs Spline $\mathrm{CO_2}$",
        ),
        (
            eq25,
            eq25,
            "rolling_30_day_hour_rmse_nox_lb",
            "zero_shot_matched_hour_rmse_nox_lb",
            r"2025 Roll vs ZS $\mathrm{NO_x}$",
        ),
        (
            eq26,
            eq26,
            "rolling_30_day_hour_rmse_nox_lb",
            "zero_shot_matched_hour_rmse_nox_lb",
            r"2026 Roll vs ZS $\mathrm{NO_x}$",
        ),
        (
            eq25,
            sp25,
            "rolling_30_day_hour_rmse_nox_lb",
            "rolling_30_day_hour_rmse_nox_lb",
            r"2025 Net vs Spline $\mathrm{NO_x}$",
        ),
        (
            eq26,
            sp26,
            "rolling_30_day_hour_rmse_nox_lb",
            "rolling_30_day_hour_rmse_nox_lb",
            r"2026 Net vs Spline $\mathrm{NO_x}$",
        ),
    ]
    mat_b = np.full((len(row_specs), len(u_ids)), np.nan)
    win_badges = []
    for ri, (df_n, df_d, cn, cd, _) in enumerate(row_specs):
        wc, tc_n = 0, 0
        for ui, uid in enumerate(u_ids):
            if uid in df_n.index and uid in df_d.index:
                vn = float(df_n.loc[uid, cn])
                vd = float(df_d.loc[uid, cd])
                if np.isfinite(vn) and np.isfinite(vd) and vd > 1e-9:
                    pct = 100.0 * (vn - vd) / vd
                    mat_b[ri, ui] = pct
                    tc_n += 1
                    if pct < 0:
                        wc += 1
        win_badges.append(f"{wc}/{tc_n}")

    im_b = ax_b.imshow(
        mat_b, aspect="auto", cmap=CMAP_FJORD_ROSE, vmin=-65.0, vmax=65.0, interpolation="nearest"
    )
    for ui in range(1, len(u_ids)):
        ax_b.axvline(ui - 0.5, color=WHITE, lw=0.55)
    for ri in range(1, len(row_specs)):
        ax_b.axhline(ri - 0.5, color=CHARCOAL if ri == 4 else WHITE, lw=0.95 if ri == 4 else 0.55)

    for ri in range(len(row_specs)):
        ax_b.text(
            len(u_ids) - 0.35,
            ri,
            f"  {win_badges[ri]} better",
            va="center",
            ha="left",
            fontsize=4.85,
            fontweight="bold" if int(win_badges[ri].split("/")[0]) >= 15 else "normal",
            color=FJORD_DEEP if int(win_badges[ri].split("/")[0]) >= 15 else SLATE_DARK,
            clip_on=False,
        )

    ax_b.set_yticks(np.arange(len(row_specs)), [r[4] for r in row_specs], fontsize=4.95)
    ax_b.set_xticks(np.arange(len(u_ids)), [f"U{i+1}" for i in range(len(u_ids))], fontsize=5.5)
    ax_b.set_xlabel("20 held-out unseen parent utilities (color-coded % RMSE change)", fontsize=6.4)
    for sp in ax_b.spines.values():
        sp.set_color(SLATE)
        sp.set_linewidth(0.55)

    cb_b = fig.add_axes([0.662, 0.486, 0.208, 0.008])
    cbb = fig.colorbar(im_b, cax=cb_b, orientation="horizontal")
    cbb.outline.set_linewidth(0.4)
    cbb.ax.tick_params(labelsize=5.0, length=1.8, pad=1)
    cb_b.set_title("RMSE change (%, blue = better)", fontsize=5.1, pad=2, color=MUTE)

    panel_header(
        fig,
        0.030,
        0.238,
        "c",
        "Equal-parent nominal 90% coverage & width",
        "Causal pre-$t_0$ parent-weighted recalibration",
    )
    ax_c1 = fig.add_axes([0.118, 0.048, 0.168, 0.132])
    ax_c2 = fig.add_axes([0.320, 0.048, 0.155, 0.132])
    style_axis(ax_c1, grid="x")
    style_axis(ax_c2, grid="x")

    conf_slices = [
        ("2026Q1–Q3 unseen", "may_sep", "26 M\u2013S"),
        ("2026Q1–Q3 unseen", "all", "26 All"),
        ("2025 unseen", "may_sep", "25 M\u2013S"),
        ("2025 unseen", "all", "25 All"),
    ]
    yc = np.arange(len(conf_slices))
    ax_c1.axvline(90.0, color=CHARCOAL, lw=0.9, ls="--", zorder=4)
    for yi, (ck, sk, _) in enumerate(conf_slices):
        rj = fb[
            (fb["cohort"] == ck)
            & (fb["season_filter"] == sk)
            & (fb["adaptation_mode"] == "january_30_day")
            & (fb["scope"] == "Complete trajectories")
            & (fb["model_name"] == "equiv_grey_net")
        ]
        rr = fb[
            (fb["cohort"] == ck)
            & (fb["season_filter"] == sk)
            & (fb["adaptation_mode"] == "rolling_30_day")
            & (fb["scope"] == "Complete trajectories")
            & (fb["model_name"] == "equiv_grey_net")
        ]
        rz = fb[
            (fb["cohort"] == ck)
            & (fb["season_filter"] == sk)
            & (fb["adaptation_mode"] == "zero_shot")
            & (fb["scope"] == "Complete trajectories")
            & (fb["model_name"] == "equiv_grey_net")
        ]
        cj = float(rj["parent_weighted_joint_coverage"].iloc[0]) * 100.0 if not rj.empty else np.nan
        cr = float(rr["parent_weighted_joint_coverage"].iloc[0]) * 100.0 if not rr.empty else np.nan
        wz = float(rz["median_co2_full_width_t"].iloc[0]) if not rz.empty else np.nan
        wr = float(rr["median_co2_full_width_t"].iloc[0]) if not rr.empty else np.nan

        ax_c1.barh(
            yi - 0.17,
            cj,
            height=0.30,
            facecolor=ROSE_BLUSH if cj < 90 else tint(SLATE, 0.30),
            edgecolor=ROSE if cj < 90 else SLATE,
            lw=0.6,
            label="Jan 30-d" if yi == 0 else None,
        )
        ax_c1.barh(
            yi + 0.17,
            cr,
            height=0.30,
            facecolor=FJORD,
            edgecolor=FJORD_DEEP,
            lw=0.6,
            label="Roll 30-d" if yi == 0 else None,
        )
        ax_c1.text(
            min(cr + 0.5, 99.8),
            yi + 0.17,
            f"{cr:.1f}%",
            va="center",
            fontsize=5.0,
            fontweight="bold",
            color=FJORD_DEEP,
        )

        ax_c2.barh(
            yi - 0.17,
            wz,
            height=0.30,
            facecolor=tint(SLATE, 0.28),
            edgecolor=SLATE,
            lw=0.6,
            label="ZS" if yi == 0 else None,
        )
        ax_c2.barh(
            yi + 0.17,
            wr,
            height=0.30,
            facecolor=FJORD_MID,
            edgecolor=FJORD_DEEP,
            lw=0.6,
            label="Roll" if yi == 0 else None,
        )
        ax_c2.text(
            wr + 6, yi + 0.17, f"{wr:.0f}t", va="center", fontsize=5.0, fontweight="bold", color=FJORD_DEEP
        )

    ax_c1.set_yticks(yc, [c[2] for c in conf_slices], fontsize=5.7)
    ax_c2.set_yticks(yc, [])
    ax_c1.set_xlim(74, 105)
    ax_c2.set_xlim(0, 620)
    ax_c1.set_xlabel("Coverage (%)", fontsize=6.1)
    ax_c2.set_xlabel(r"$\mathrm{CO_2}$ width (t)", fontsize=6.1)
    ax_c1.legend(
        frameon=False, fontsize=4.9, loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, columnspacing=0.5
    )
    ax_c2.legend(
        frameon=False, fontsize=4.9, loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, columnspacing=0.5
    )

    panel_header(
        fig,
        0.518,
        0.238,
        "d",
        "Counterfactual decision regret & donor-support shrinkage",
        "Left: Seen (n=62) & Unseen (n=9, 6) S−K regret  ·  Right: Donor weight cap",
    )
    ax_d1 = fig.add_axes([0.578, 0.048, 0.172, 0.124])
    ax_d2 = fig.add_axes([0.800, 0.048, 0.163, 0.124])
    style_axis(ax_d1, grid="x")
    style_axis(ax_d2, grid="y")

    rg_s25 = fd[
        (fd["cohort"] == "2025 seen")
        & (fd["season_filter"] == "all")
        & (fd["adaptation_mode"] == "frozen")
        & (fd["scope"] == "Shutdown minus keep")
    ]
    rg_s26 = fd[
        (fd["cohort"] == "2026Q1–Q3 seen")
        & (fd["season_filter"] == "all")
        & (fd["adaptation_mode"] == "frozen")
        & (fd["scope"] == "Shutdown minus keep")
    ]
    rg_u25 = fd[
        (fd["cohort"] == "2025 unseen")
        & (fd["season_filter"] == "all")
        & (fd["adaptation_mode"] == "rolling_30_day")
        & (fd["scope"] == "Shutdown minus keep")
    ]
    rg_u26 = fd[
        (fd["cohort"] == "2026Q1–Q3 unseen")
        & (fd["season_filter"] == "all")
        & (fd["adaptation_mode"] == "rolling_30_day")
        & (fd["scope"] == "Shutdown minus keep")
    ]

    mdls_d = [
        ("iso_msg_uc", "MSG-UC"),
        ("catboost", "CatBoost"),
        ("config_graph_spline", "Spline"),
        ("equiv_grey_net", "EquivNet"),
    ]
    yd = np.arange(len(mdls_d))
    v_seen, v_u25, v_u26 = [], [], []
    for mk, _ in mdls_d:
        s1 = rg_s25[rg_s25["model_name"] == mk]
        s2 = rg_s26[rg_s26["model_name"] == mk]
        u1 = rg_u25[rg_u25["model_name"] == mk]
        u2 = rg_u26[rg_u26["model_name"] == mk]
        n1 = float(s1["tasks"].iloc[0]) if not s1.empty else 27.0
        n2 = float(s2["tasks"].iloc[0]) if not s2.empty else 35.0
        r_s1 = float(s1["parent_weighted_regret_nox_lb"].iloc[0]) if not s1.empty else 0.0
        r_s2 = float(s2["parent_weighted_regret_nox_lb"].iloc[0]) if not s2.empty else 0.0
        v_seen.append((n1 * r_s1 + n2 * r_s2) / max(n1 + n2, 1.0))
        v_u25.append(float(u1["parent_weighted_regret_nox_lb"].iloc[0]) if not u1.empty else 0.0)
        v_u26.append(float(u2["parent_weighted_regret_nox_lb"].iloc[0]) if not u2.empty else 0.0)

    ax_d1.barh(
        yd - 0.22,
        v_seen,
        height=0.20,
        facecolor=tint(SLATE, 0.36),
        edgecolor=SLATE_DARK,
        lw=0.45,
        label="Seen (62)",
    )
    ax_d1.barh(yd + 0.00, v_u25, height=0.20, facecolor=ROSE_BLUSH, edgecolor=ROSE, lw=0.45, label="25 Uns (9)")
    ax_d1.barh(
        yd + 0.22, v_u26, height=0.20, facecolor=FJORD, edgecolor=FJORD_DEEP, lw=0.45, label="26 Uns (6)"
    )
    for yi in range(len(mdls_d)):
        ax_d1.text(
            v_u26[yi] + 1.1,
            yi + 0.22,
            f"{v_u26[yi]:.1f}",
            va="center",
            fontsize=4.40,
            fontweight="bold" if yi == 3 else "normal",
            color=FJORD_DEEP if yi == 3 else CHARCOAL,
        )
        if v_seen[yi] >= 30.0:
            ax_d1.text(
                v_seen[yi] + 1.1, yi - 0.22, f"{v_seen[yi]:.1f}", va="center", fontsize=4.30, color=SLATE_DARK
            )
    ax_d1.set_yticks(yd, [m[1] for m in mdls_d], fontsize=5.35)
    ax_d1.set_xlim(0, max(max(v_seen), max(v_u26), 46.7) * 1.25)
    ax_d1.set_xlabel(r"$\mathrm{NO_x}$ regret (lb)", fontsize=6.0)
    ax_d1.legend(
        frameon=False,
        fontsize=4.30,
        loc="lower center",
        bbox_to_anchor=(0.50, 1.01),
        ncol=3,
        columnspacing=0.4,
        handlelength=0.8,
    )

    d_cells = donor.copy()
    bin_lbls = ["0", "1", "2", "3–5", "6+"]
    d_cells["sup_bin"] = pd.cut(d_cells["n_donor_parents"], bins=[-1, 0, 1, 2, 5, 999], labels=bin_lbls)
    xb_d = np.arange(len(bin_lbls))
    w_meds = [
        (
            float(d_cells[d_cells["sup_bin"] == bl]["dependent_hardware_weight"].median() * 100.0)
            if not d_cells[d_cells["sup_bin"] == bl].empty
            else 0.0
        )
        for bl in bin_lbls
    ]
    bar_cols_d = [ROSE_BLUSH, OCHRE, FJORD_MID, FJORD_MID, FJORD_DEEP]
    ax_d2.bar(xb_d, w_meds, width=0.56, color=bar_cols_d, edgecolor=CHARCOAL, lw=0.55)
    for xi, wv in zip(xb_d, w_meds):
        ax_d2.text(
            xi,
            wv + 1.1,
            f"{wv:.1f}%",
            ha="center",
            va="bottom",
            fontsize=4.60,
            fontweight="bold",
            color=OCHRE_DEEP if xi == 1 else FJORD_DEEP,
        )
    ax_d2.set_xticks(xb_d, bin_lbls, fontsize=5.3)
    ax_d2.set_ylim(0, max(max(w_meds) * 1.28, 35.0))
    ax_d2.set_xlabel("Donor parents $m$", fontsize=6.0)
    ax_d2.set_ylabel("Cell wt. (%)", fontsize=6.0)

    return save_figure(fig, fig_dir / "fig5_prospective_benchmark_and_conformal")


def _map_action_family(s: str) -> str:
    txt = str(s)
    if "Hold" in txt:
        return "Hold"
    if "Consolidate" in txt:
        return "Consolidate"
    if "Split" in txt:
        return "Warm 1+1"
    if "Shutdown" in txt:
        return "Shutdown"
    return "Turndown"


def fig6(data_dir: Path, fig_dir: Path) -> list[Path]:
    """Compare dispatch trade-offs, start costs and owner-level policy gains."""
    par_f = load_table(data_dir, "fig6_same_service_pareto_milp")
    pmap = load_table(
        data_dir,
        "fig6_pretrough_policy_map",
        columns=["window", "regime_slice", "stratum", "boundary", "policy", "action_family"],
    )
    wear = load_table(data_dir, "fig6_wear_tipping_2d_gt_st")
    dr = load_table(data_dir, "fig6_pareto_frontier_dr")
    owner_data = load_table(data_dir, "fig6_tmle_bootstrap_and_parents")

    ah_tot = int(
        dr[
            (dr["stratum"] == "all")
            & (dr["scope"] == "all")
            & (dr["aux_scaling"] == "net_gross_aligned")
            & (dr["policy"] == "Always Hold")
        ]["used"].sum()
    )

    fig = create_figure(
        r"Shadow-price fleet trade-offs, commitment transitions, and observational $\mathrm{TMLE}$ evaluation",
        f"101 plants & 29,441 24-h windows (392.8 TWh) + {ah_tot:,}-entry policy-targeted bounded-TMLE evaluation",
        width=7.48,
        height=7.85,
    )

    # Stack emissions, grid offsets and policy trade-offs
    panel_header(
        fig,
        0.030,
        0.898,
        "a",
        r"Stack-vs-grid decomposition & $\mathrm{CO_2}$–$\mathrm{NO_x}$ policy trade-off",
        "29,441 windows (stack + BA grid = net) & 5,536 nonattain. windows",
    )
    ax_a1 = fig.add_axes([0.076, 0.578, 0.184, 0.258])
    ax_a2 = fig.add_axes([0.328, 0.578, 0.162, 0.258])
    style_axis(ax_a1, grid="y")
    style_axis(ax_a2, grid="both")

    fm_all = (
        par_f[
            (par_f["regime_slice"] == "full_market_fleet")
            & (par_f["boundary"] == "ba_cems_marginal")
            & (par_f["period"] == "all_2025_2026q3")
            & (par_f["stratum"] == "all")
            & (par_f["topology_group"] == "all")
        ]
        .groupby("policy", as_index=False)[
            [
                "windows",
                "changed_windows",
                "co2_ton",
                "stack_afternoon_nox_lb",
                "grid_replacement_afternoon_nox_lb",
                "net_system_afternoon_nox_lb",
            ]
        ]
        .sum()
        .set_index("policy")
        .reindex(POL_SEQ)
    )
    act_pols = POL_SEQ[1:]
    xp = np.arange(len(act_pols))
    d_stk = (
        fm_all.loc[act_pols, "stack_afternoon_nox_lb"].to_numpy()
        - float(fm_all.loc["Fuel-Min", "stack_afternoon_nox_lb"])
    ) / 1000.0
    d_grd = (
        fm_all.loc[act_pols, "grid_replacement_afternoon_nox_lb"].to_numpy()
        - float(fm_all.loc["Fuel-Min", "grid_replacement_afternoon_nox_lb"])
    ) / 1000.0
    d_sys = (
        fm_all.loc[act_pols, "net_system_afternoon_nox_lb"].to_numpy()
        - float(fm_all.loc["Fuel-Min", "net_system_afternoon_nox_lb"])
    ) / 1000.0

    ax_a1.axvspan(2.5, 5.5, facecolor=OCHRE_TINT, alpha=0.90, zorder=0)
    ax_a1.fill_between(xp, 0, d_sys, facecolor=tint(FJORD, 0.14), edgecolor="none", zorder=1)
    ax_a1.axhline(0.0, color=CHARCOAL, lw=0.65, ls=":", zorder=2)
    ax_a1.bar(
        xp - 0.15,
        d_stk,
        width=0.28,
        facecolor=ROSE,
        edgecolor=CHARCOAL,
        lw=0.4,
        zorder=3,
        label=f"Stack ({d_stk[-1]:+.0f}k)",
    )
    ax_a1.bar(
        xp + 0.15,
        d_grd,
        width=0.28,
        facecolor=OCHRE,
        edgecolor=CHARCOAL,
        lw=0.4,
        zorder=3,
        label=f"BA grid ({d_grd[-1]:+.0f}k)",
    )
    ax_a1.plot(xp, d_sys, color=FJORD_DEEP, lw=1.65, zorder=4)
    ax_a1.scatter(
        xp,
        d_sys,
        s=20,
        marker="D",
        facecolor=CHARCOAL,
        edgecolor=WHITE,
        lw=0.45,
        zorder=5,
        label=f"Net ({d_sys[-1]:+.0f}k)",
    )
    ax_a1.set_ylim(min(float(d_sys.min()) * 1.13, -495.0), 42.0)
    ax_a1.text(
        4.0, 34.0, "15k–40k/sh.t", ha="center", va="top", fontsize=4.65, fontweight="bold", color=OCHRE_DEEP
    )
    ax_a1.set_xticks([0, 1, 3, 5, 6], ["2.5k", "5k", "15k", "40k", "Min"], fontsize=5.3)
    ax_a1.set_xlabel("Shadow price (USD/short ton)", fontsize=5.75)
    ax_a1.set_ylabel(r"$\Delta\mathrm{NO_x}$ vs Fuel ($10^3$ lb)", fontsize=6.0)
    ax_a1.legend(
        frameon=True, facecolor=WHITE, framealpha=0.92, edgecolor="none", fontsize=4.7, loc="lower left"
    )

    p_na = (
        par_f[
            (par_f["regime_slice"] == "full_market_fleet")
            & (par_f["period"] == "all_2025_2026q3")
            & (par_f["stratum"] == "May-Sep morning ozone nonattainment")
            & (par_f["topology_group"] == "all")
        ]
        .groupby(["boundary", "policy"], as_index=False)[["co2_ton", "net_system_afternoon_nox_lb"]]
        .sum()
    )
    ax_a2.axhline(0.0, color=CHARCOAL, lw=0.65, ls=":")
    ax_a2.axvline(0.0, color=CHARCOAL, lw=0.65, ls=":")

    for bnd_k, col_b, ls_b, lbl_b in [
        ("high_solar_curtailment", FJORD_MID, ":", "Solar curt."),
        ("ba_cems_marginal", FJORD_DEEP, "-", "BA marginal"),
        ("ba_peaker_non_ccgt", ROSE, "--", "Peaker bnd."),
    ]:
        sb = p_na[p_na["boundary"] == bnd_k].set_index("policy").reindex(POL_SEQ).dropna()
        if not sb.empty:
            cx = (sb["co2_ton"].to_numpy() - float(sb["co2_ton"].iloc[0])) / 1000.0
            ny = (
                sb["net_system_afternoon_nox_lb"].to_numpy() - float(sb["net_system_afternoon_nox_lb"].iloc[0])
            ) / 1000.0
            ax_a2.plot(cx, ny, color=col_b, ls=ls_b, lw=1.65, label=lbl_b, zorder=4)
            if bnd_k == "ba_cems_marginal":
                ax_a2.fill_between(cx, 0, ny, facecolor=tint(FJORD, 0.14), edgecolor="none", zorder=1)
                ax_a2.scatter(
                    cx[[2, 4, 7]],
                    ny[[2, 4, 7]],
                    s=18,
                    marker="D",
                    facecolor=OCHRE,
                    edgecolor=CHARCOAL,
                    lw=0.5,
                    zorder=5,
                )

    ax_a2.set_xlabel(r"$\Delta\mathrm{CO_2}$ ($10^3$ t)", fontsize=6.0)
    ax_a2.set_ylabel(r"Nonattain. $\Delta\mathrm{NO_x}$ ($10^3$ lb)", fontsize=5.9)
    ax_a2.legend(
        frameon=True, facecolor=WHITE, framealpha=0.90, edgecolor="none", fontsize=4.8, loc="lower left"
    )

    # Schedule changes from minimum fuel to priced and minimum-NOₓ dispatch
    panel_header(
        fig,
        0.518,
        0.898,
        "b",
        "May\u2013Sep nonattainment 3-stage commitment flow & zero-import shift",
        r"Exact window-matched Fuel-Min $\rightarrow$ USD 15k/short ton $\rightarrow$ Min-$\mathrm{NO_x}$ flow (5,536 windows)",
    )
    ax_b = fig.add_axes([0.525, 0.578, 0.298, 0.258])
    ax_b_in = fig.add_axes([0.854, 0.602, 0.112, 0.215])
    ax_b.set_xlim(-0.34, 1.34)
    ax_b.set_ylim(0, 1.05)
    ax_b.set_axis_off()
    style_axis(ax_b_in, grid="y")

    pm_na = pmap[
        (pmap["regime_slice"] == "full_market_fleet")
        & (pmap["stratum"] == "May-Sep morning ozone nonattainment")
        & (pmap["boundary"] == "ba_cems_marginal")
        & pmap["policy"].isin(["Fuel-Min", "$15,000/ton", "min_afternoon_nox"])
    ].copy()
    pm_na["fam"] = pm_na["action_family"].map(_map_action_family)
    piv_w = pm_na.pivot(index="window", columns="policy", values="fam").dropna()
    tot_w = max(float(len(piv_w)), 1.0)

    fam_order = ["Hold", "Consolidate", "Warm 1+1", "Turndown", "Shutdown"]
    fam_cols = {
        "Hold": SLATE,
        "Consolidate": FJORD_DEEP,
        "Warm 1+1": OCHRE,
        "Turndown": FJORD_MID,
        "Shutdown": ROSE_DEEP,
    }
    gap = 0.022
    scale_h = (1.0 - gap * (len(fam_order) - 1)) / tot_w

    stages = [
        ("Fuel-Min", 0.00, "Fuel"),
        ("$15,000/ton", 0.466, "15k/sh.t"),
        ("min_afternoon_nox", 0.932, r"Min-$\mathrm{NO_x}$"),
    ]
    stage_pos: dict[str, dict[str, list[float]]] = {}
    for pol_k, x_left, st_lbl in stages:
        cnts = piv_w[pol_k].value_counts().reindex(fam_order).fillna(0.0)
        yc = 1.0
        stage_pos[pol_k] = {}
        for fk in fam_order:
            h_f = float(cnts[fk]) * scale_h
            stage_pos[pol_k][fk] = [yc - h_f, yc]
            if h_f > 0.005:
                ax_b.add_patch(
                    Rectangle(
                        (x_left, yc - h_f),
                        0.068,
                        h_f,
                        facecolor=fam_cols[fk],
                        edgecolor=WHITE,
                        lw=0.4,
                        zorder=4,
                    )
                )
                if pol_k == "Fuel-Min" and h_f > 0.045:
                    ax_b.text(
                        -0.02,
                        yc - 0.5 * h_f,
                        f"{fk}\n({int(cnts[fk])})",
                        ha="right",
                        va="center",
                        fontsize=4.7,
                        color=CHARCOAL,
                    )
                elif pol_k == "min_afternoon_nox" and h_f > 0.045:
                    ax_b.text(
                        1.02,
                        yc - 0.5 * h_f,
                        f"{fk}\n({int(cnts[fk])})",
                        ha="left",
                        va="center",
                        fontsize=4.7,
                        color=CHARCOAL,
                    )
            yc -= h_f + gap
        ax_b.text(
            x_left + 0.034,
            1.015,
            st_lbl,
            ha="center",
            va="bottom",
            fontsize=5.3,
            fontweight="bold",
            color=FJORD_DEEP if pol_k == "min_afternoon_nox" else CHARCOAL,
        )

    for (p_src, x_src, _), (p_dst, x_dst, _) in zip(stages[:-1], stages[1:]):
        fl = piv_w.groupby([p_src, p_dst], as_index=False).size()
        cur_s = {k: v[1] for k, v in stage_pos[p_src].items()}
        cur_d = {k: v[1] for k, v in stage_pos[p_dst].items()}
        for fk_s in fam_order:
            for fk_d in fam_order:
                r_fl = fl[(fl[p_src] == fk_s) & (fl[p_dst] == fk_d)]
                if not r_fl.empty and float(r_fl["size"].iloc[0]) > 0:
                    hw = float(r_fl["size"].iloc[0]) * scale_h
                    draw_alluvial_ribbon(
                        ax_b,
                        x_src + 0.068,
                        cur_s[fk_s] - hw,
                        cur_s[fk_s],
                        x_dst,
                        cur_d[fk_d] - hw,
                        cur_d[fk_d],
                        color=fam_cols[fk_d],
                        alpha=0.44 if fk_s != fk_d else 0.18,
                    )
                    cur_s[fk_s] -= hw
                    cur_d[fk_d] -= hw

    p_int = (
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
    sh_du = (
        100.0 * float(p_int.loc["dual_block", "changed_windows"]) / float(p_int.loc["dual_block", "windows"])
    )
    sh_sg = (
        100.0
        * float(p_int.loc["single_block", "changed_windows"])
        / float(p_int.loc["single_block", "windows"])
    )
    n_du_str = f"({int(p_int.loc['dual_block', 'changed_windows'])}/{int(p_int.loc['dual_block', 'windows'])})"
    n_sg_str = (
        f"({int(p_int.loc['single_block', 'changed_windows'])}/{int(p_int.loc['single_block', 'windows'])})"
    )

    ax_b_in.bar([0, 1], [sh_du, sh_sg], width=0.56, color=[FJORD, ROSE_MID], edgecolor=CHARCOAL, lw=0.6)
    ax_b_in.text(
        0,
        sh_du + 2.5,
        f"{sh_du:.1f}%",
        ha="center",
        va="bottom",
        fontsize=5.4,
        fontweight="bold",
        color=FJORD_DEEP,
    )
    ax_b_in.text(
        1,
        sh_sg + 2.5,
        f"{sh_sg:.1f}%",
        ha="center",
        va="bottom",
        fontsize=5.4,
        fontweight="bold",
        color=ROSE_DEEP,
    )
    ax_b_in.set_xticks([0, 1], [f"Dual\n{n_du_str}", f"Single\n{n_sg_str}"], fontsize=5.0)
    ax_b_in.set_ylim(0, max(sh_du * 1.25, 95.0))
    ax_b_in.set_ylabel("Internal shift (%)", fontsize=5.5)
    ax_b_in.set_title(
        rf"0-import (Min-$\mathrm{{NO_x}}$, {sh_du / sh_sg:.2f}×)", fontsize=4.95, fontweight="bold", pad=2.2
    )

    # Sensitivity to gas- and steam-turbine start costs
    panel_header(
        fig,
        0.030,
        0.494,
        "c",
        "2D GT & ST start-wear iso-contour map",
        "Dual-header active schedule share (%) at USD 5k/short ton & USD 4.50/MMBtu",
    )
    ax_c = fig.add_axes([0.088, 0.148, 0.355, 0.280])
    style_axis(ax_c, grid="none")

    w_du = (
        wear[
            (wear["regime_slice"] == "full_market_fleet")
            & (wear["topology_group"] == "dual_block")
            & np.isclose(wear["gas_usd_per_mmbtu"], 4.5)
            & (wear["gt_wear_usd"] <= 15000)
        ]
        .groupby(["gt_wear_usd", "st_wear_usd"], as_index=False)[["windows", "active_windows"]]
        .sum()
    )
    w_du["pct"] = 100.0 * w_du["active_windows"] / np.maximum(w_du["windows"], 1)
    piv_wear = w_du.pivot(index="st_wear_usd", columns="gt_wear_usd", values="pct").sort_index()
    gx = piv_wear.columns.to_numpy(dtype=float) / 1000.0
    sy = piv_wear.index.to_numpy(dtype=float) / 1000.0
    ZZ = piv_wear.to_numpy(dtype=float)

    cf_w = ax_c.contourf(gx, sy, ZZ, levels=12, cmap=CMAP_FJORD)
    cs_w = ax_c.contour(gx, sy, ZZ, levels=[11.5, 14.5, 17.0, 19.0], colors=CHARCOAL, linewidths=0.70)
    clbls_w = ax_c.clabel(cs_w, fmt="%.1f%%", fontsize=5.4, inline=True)
    for t_w in clbls_w:
        t_w.set_color(CHARCOAL)
        t_w.set_fontweight("bold")
        t_w.set_path_effects([pe.withStroke(linewidth=2.2, foreground=WHITE)])
    cb_w = fig.colorbar(cf_w, ax=ax_c, pad=0.025, fraction=0.048)
    cb_w.outline.set_linewidth(0.45)
    cb_w.ax.tick_params(labelsize=5.6)
    cb_w.set_label("Active dual windows (%)", fontsize=6.0)
    ax_c.set_xlabel(r"GT start-wear cost ($\mathrm{USD\,10^3}$ / GT start)", fontsize=6.5)
    ax_c.set_ylabel(r"ST start-wear cost ($\mathrm{USD\,10^3}$ / ST start)", fontsize=6.5)

    # Owner-level policy gains and permutation inference
    panel_header(
        fig,
        0.518,
        0.494,
        "d",
        "Corporate-parent TMLE\u2013EIF gains & randomization inference",
        "All 73 owners on symlog axis (diamonds = weighted mean; bars = group 95% CI)",
    )
    ax_d = fig.add_axes([0.625, 0.148, 0.342, 0.280])
    style_axis(ax_d, grid="x")
    ax_d.set_xscale("symlog", linthresh=100.0, linscale=1.0)

    ap_sub = owner_data[owner_data["aux_scaling"] == "net_gross_aligned"].copy()
    ap_sub["gain_lb"] = -ap_sub["delta_reported_net"].astype(float)

    lanes = [
        ("nonattainment", "min_afternoon_nox", "single", 0.0, ROSE_MID, "Nonattain. Single\n(29 strata)"),
        ("nonattainment", "min_afternoon_nox", "dual", 0.85, FJORD_MID, "Nonattain. Dual\n(4 strata)"),
        ("full_fleet", "$5,000/ton", "single", 2.05, ROSE, "Fleet Single ($5k)\n(60 owners)"),
        ("full_fleet", "$5,000/ton", "dual", 2.90, FJORD, "Fleet Dual ($5k)\n(13 owners)"),
        ("full_fleet", "min_afternoon_nox", "single", 4.10, ROSE_DEEP, "Fleet Single (MinN)\n(60 owners)"),
        ("full_fleet", "min_afternoon_nox", "dual", 4.95, FJORD_DEEP, "Fleet Dual (MinN)\n(13 owners)"),
    ]
    ax_d.axvline(0.0, color=CHARCOAL, lw=0.90, ls="--", zorder=2)
    rng_jit = np.random.default_rng(202608)

    all_gv = []
    for scp_k, pol_k, topo_k, y_row, col_l, _ in lanes:
        ps = ap_sub[
            (ap_sub["scope"] == scp_k)
            & (ap_sub["policy"] == pol_k)
            & (ap_sub["row_type"] == "parent_summary")
            & (ap_sub["topology"] == topo_k)
        ]
        if ps.empty:
            continue
        gv = ps["gain_lb"].to_numpy()
        all_gv.extend(gv.tolist())
        sz = np.clip(8.0 + 0.35 * np.sqrt(ps["n_entries"].to_numpy()), 10.0, 44.0)
        yj = (
            y_row + rng_jit.uniform(-0.14, 0.14, size=len(gv))
            if len(gv) > 5
            else np.linspace(y_row - 0.10, y_row + 0.10, len(gv))
        )
        ax_d.scatter(gv, yj, s=sz, facecolor=tint(col_l, 0.65), edgecolor=col_l, lw=0.75, zorder=4)

        has_w = (
            ("precision_weight" in ps.columns)
            and ps["precision_weight"].notna().all()
            and bool((ps["precision_weight"] > 0).any())
        )
        if has_w:
            pw = ps["precision_weight"].to_numpy(dtype=float)
            wn = pw / pw.sum()
            g_mean = float(np.sum(wn * gv))
            q_h = float(np.sum(wn**2))
            se_g = (
                float(np.sqrt((q_h / max(1.0 - q_h, 1e-12)) * np.sum(wn * ((gv - g_mean) ** 2))))
                if q_h < 1.0 - 1e-12
                else 0.0
            )
        else:
            g_mean = float(gv.mean())
            se_g = float(gv.std(ddof=1) / np.sqrt(max(len(gv), 1))) if len(gv) > 1 else 0.0
        ci_lo_d, ci_hi_d = g_mean - 1.96 * se_g, g_mean + 1.96 * se_g
        ax_d.plot([ci_lo_d, ci_hi_d], [y_row, y_row], color=CHARCOAL, lw=1.25, zorder=5)
        ax_d.plot([ci_lo_d, ci_lo_d], [y_row - 0.10, y_row + 0.10], color=CHARCOAL, lw=0.95, zorder=5)
        ax_d.plot([ci_hi_d, ci_hi_d], [y_row - 0.10, y_row + 0.10], color=CHARCOAL, lw=0.95, zorder=5)
        ax_d.scatter(
            [g_mean],
            [y_row],
            s=36,
            marker="D",
            facecolor=OCHRE if topo_k == "dual" else WHITE,
            edgecolor=CHARCOAL,
            lw=0.85,
            zorder=6,
        )

    for scp_k, pol_k, y_mid in [
        ("nonattainment", "min_afternoon_nox", 0.42),
        ("full_fleet", "$5,000/ton", 2.48),
        ("full_fleet", "min_afternoon_nox", 4.52),
    ]:
        rs_pr = ap_sub[
            (ap_sub["scope"] == scp_k)
            & (ap_sub["policy"] == pol_k)
            & (ap_sub["row_type"] == "precision_randomization_summary")
        ]
        rs_eq = ap_sub[
            (ap_sub["scope"] == scp_k)
            & (ap_sub["policy"] == pol_k)
            & (ap_sub["row_type"] == "randomization_summary")
        ]
        if not rs_pr.empty:
            r0 = rs_pr.iloc[0]
            diff_v = float(r0["contrast_dual_minus_single"])
            pv = (
                float(r0["reported_p_studentized"])
                if pd.notna(r0.get("reported_p_studentized"))
                else float(r0["reported_p_permutation"])
            )
            p_tag = rf"$\Delta_w={diff_v:+.1f}$ lb" + "\n" + rf"$p_{{\mathrm{{stud}}}}={pv:.3f}$"
        elif not rs_eq.empty:
            r0 = rs_eq.iloc[0]
            diff_v = float(r0["contrast_dual_minus_single"])
            pv = (
                float(r0["reported_p_exact"])
                if pd.notna(r0["reported_p_exact"])
                else float(r0["reported_p_permutation"])
            )
            p_tag = rf"$\Delta={diff_v:+.1f}$ lb" + "\n" + rf"$p={pv:.3f}$"
        else:
            continue
        ax_d.text(
            0.985,
            (y_mid + 0.45) / 5.90,
            p_tag,
            transform=ax_d.transAxes,
            va="center",
            ha="right",
            fontsize=4.75,
            fontweight="bold" if pv < 0.05 else "normal",
            color=FJORD_DEEP if pv < 0.05 else MUTE,
            bbox=dict(
                boxstyle="round,pad=0.09",
                facecolor=FJORD_TINT if pv < 0.05 else SURFACE,
                alpha=0.92,
                edgecolor=FJORD if pv < 0.05 else MIST,
                lw=0.45,
            ),
            zorder=8,
        )

    xmin_d = min(min(all_gv) * 1.15, -850.0) if all_gv else -850.0
    xmax_d = max(max(all_gv) * 1.35, 2600.0) if all_gv else 2600.0
    ax_d.set_yticks([l[3] for l in lanes], [l[5] for l in lanes], fontsize=5.15)
    ax_d.set_xlim(xmin_d, xmax_d)
    ax_d.set_xticks([-600, -100, 0, 100, 600], ["-600", "-100", "0", "100", "600"], fontsize=5.3)
    ax_d.set_ylim(-0.45, 5.45)
    ax_d.set_xlabel(r"Owner gain = Reported $-$ Policy net $\mathrm{NO_x}$ (lb / entry, symlog)", fontsize=5.9)

    rs_min_pr = ap_sub[
        (ap_sub["scope"] == "full_fleet")
        & (ap_sub["policy"] == "min_afternoon_nox")
        & (ap_sub["row_type"] == "precision_randomization_summary")
    ]
    rs_min_eq = ap_sub[
        (ap_sub["scope"] == "full_fleet")
        & (ap_sub["policy"] == "min_afternoon_nox")
        & (ap_sub["row_type"] == "randomization_summary")
    ]
    ah25 = dr[
        (dr["stratum"] == "all")
        & (dr["scope"] == "all")
        & (dr["aux_scaling"] == "net_gross_aligned")
        & (dr["period"] == 2025)
        & (dr["policy"] == "Always Hold")
    ].iloc[0]
    ah26 = dr[
        (dr["stratum"] == "all")
        & (dr["scope"] == "all")
        & (dr["aux_scaling"] == "net_gross_aligned")
        & (dr["period"] == 2026)
        & (dr["policy"] == "Always Hold")
    ].iloc[0]
    dw_min = (
        float(rs_min_pr["contrast_dual_minus_single"].iloc[0])
        if not rs_min_pr.empty
        else float(rs_min_eq["contrast_dual_minus_single"].iloc[0])
    )
    pw_min = (
        float(rs_min_pr["reported_p_studentized"].iloc[0])
        if not rs_min_pr.empty
        else float(rs_min_eq["reported_p_permutation"].iloc[0])
    )

    ban = fig.add_axes([0.030, 0.025, 0.940, 0.050])
    ban.set_xlim(0, 1)
    ban.set_ylim(0, 1)
    ban.set_axis_off()
    ban.add_patch(
        FancyBboxPatch(
            (0.0, 0.05),
            1.0,
            0.90,
            boxstyle="round,pad=0.01,rounding_size=0.02",
            facecolor=FJORD_TINT,
            edgecolor=FJORD,
            lw=0.75,
        )
    )
    ban.text(
        0.50,
        0.50,
        rf"Three-Regime Dispatch Synthesis: Always Hold breaches catalog minimum load in 54.0% of morning troughs and adds +310–329 t $\mathrm{{CO_2}}$/entry onsite (cutting {float(ah25['delta_reported_net']):+.1f}/{float(ah26['delta_reported_net']):+.1f} lb/entry net $\mathrm{{NO_x}}$ only"
        "\n"
        rf"when midday gas displaces BA fossil units); unpriced coarse templates detect no significant 73-owner gain difference ($\Delta_w = {dw_min:+.1f}$ lb/entry, $p_{{\mathrm{{stud}}}} = {pw_min:.2f}$), whereas priced continuous MILP cuts stack & net $\mathrm{{NO_x}}$ across all grid boundaries ({sh_du:.1f}% vs {sh_sg:.1f}% 0-import).",
        ha="center",
        va="center",
        fontsize=4.80,
        color=CHARCOAL,
    )

    return save_figure(fig, fig_dir / "fig6_pretrough_pareto_and_wear_frontier")
