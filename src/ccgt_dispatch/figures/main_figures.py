"""Main manuscript figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patheffects as pe
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle, Patch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.ndimage import label as connected_components
from scipy.stats import binomtest, gaussian_kde, wilcoxon

from ..dispatch import shadow_price_objective
from ..io import load_table, matched_forecasts
from ..tables import GRID, NET, STACK, WARM, replay_table
from ..tmle_inference import weighted_arm_moments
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
    RULE,
    SLATE,
    SLATE_DARK,
    SURFACE,
    WHITE,
    create_figure,
    draw_alluvial_ribbon,
    draw_halfeye_horizontal,
    draw_load_envelope,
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

    fig = create_figure(width=8.2, height=7.3)

    panel_header(fig, 0.03, 0.974, "a", "Ozone designations and plant locations")
    draw_fleet_map(fig, geo_dir, counties_df, blocks_df)

    map_keys = [
        (0.034, "Topology", [
            Line2D([], [], ls="", marker=shape, color=CHARCOAL, ms=3.7, label=label)
            for shape, label in [("o", "Single header"), ("D", "Dual header")]
        ]),
        (0.177, "Plant ozone status", [
            Patch(facecolor=FJORD_MID, label="Attainment / maint."),
            Patch(facecolor=ROSE, label="Nonattainment"),
        ]),
        (0.346, "County shading", [
            Patch(facecolor=ROSE_BLUSH, label="Nonattainment"),
            Patch(facecolor=FJORD_ICE, label="Maintenance"),
        ]),
    ]
    for left, title, handles in map_keys:
        fig.legend(handles=handles, title=title, title_fontproperties={"weight": "bold", "size": 6.4},
                   loc="upper left", bbox_to_anchor=(left, 0.94), alignment="left", handlelength=1.15,
                   handletextpad=0.6, fontsize=6.2, frameon=False, labelspacing=0.3, borderaxespad=0)

    panel_header(fig, 0.518, 0.974, "b", "Guadalupe summer dispatch")
    duck_df = duck_df.sort_values("hour_index").reset_index(drop=True)
    xh = np.arange(len(duck_df))

    ax_b1 = fig.add_axes([0.580, 0.787, 0.375, 0.119])
    ax_b2 = fig.add_axes([0.580, 0.679, 0.375, 0.070])
    ax_b3 = fig.add_axes([0.580, 0.538, 0.375, 0.116])
    for axb in (ax_b1, ax_b3):
        style_axis(axb, grid="y")
        for i_h, hr_l in enumerate(duck_df["hour_lst"]):
            if 13 <= int(hr_l) <= 17:
                axb.axvspan(i_h - 0.5, i_h + 0.5, facecolor=ROSE_TINT, alpha=0.95, zorder=0)

    sol_gw = duck_df["solar_mw"].to_numpy() / 1000.0
    net_gw = duck_df["net_load_mw"].to_numpy() / 1000.0
    ax_b1.fill_between(xh, 0, sol_gw, facecolor=FJORD_TINT, edgecolor=FJORD_MID, lw=0.95)
    ax_b1.plot(xh, net_gw, color=FJORD_DEEP, lw=1.60)
    for date, day in duck_df.groupby("date_lst"):
        center = day.hour_index.mean()
        if day.hour_index.min() > 0:
            for axis in (ax_b1, ax_b3):
                axis.axvline(day.hour_index.min() - 0.5, color=SLATE, lw=0.45, ls=":")
        ax_b1.text(
            center,
            1.06,
            pd.Timestamp(date).strftime("%d %b %Y"),
            transform=ax_b1.get_xaxis_transform(),
            ha="center",
            fontsize=6.6,
        )
    ax_b1.text(2.0, net_gw.max() * 1.06, "Net load", color=FJORD_DEEP, fontsize=6.5)
    ax_b1.text(21, sol_gw.max() * 0.32, "Solar", color=FJORD, fontsize=6.5)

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
    commitment = [
        Patch(facecolor=col, label=name, edgecolor=MIST if name == "Offline" else "none", lw=0.5)
        for col, name in [
            (FJORD, "Online"),
            (FJORD_ICE, "Partial hour"),
            (SURFACE, "Offline"),
            (ROSE, "Restart"),
        ]
    ]
    ax_b2.legend(
        handles=commitment,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=4,
        fontsize=6.1,
        frameon=False,
        columnspacing=0.8,
        handlelength=1.1,
    )

    nox_tot = duck_df["nox_lb"].to_numpy()
    nox_exc = np.clip(
        duck_df.get("excess_nox_lb", pd.Series(np.zeros(len(duck_df)))).fillna(0.0).to_numpy(), 0.0, None
    )
    nox_base = np.maximum(nox_tot - nox_exc, 0.0)
    ax_b3.fill_between(
        xh, 0, nox_base, facecolor=FJORD_TINT, edgecolor="none", zorder=2
    )
    ax_b3.plot(xh, nox_base, color=FJORD_MID, lw=1.15, zorder=3)
    ax_b3.fill_between(
        xh,
        nox_base,
        nox_tot,
        where=nox_exc > 0.5,
        interpolate=True,
        facecolor=tint(ROSE, 0.48),
        edgecolor=ROSE,
        lw=1.0,
        zorder=4,
    )
    ign_rows = duck_df[duck_df["startup_emission_records"] > 0]
    if not ign_rows.empty:
        i0 = int(ign_rows["hour_index"].iloc[0])
        jump_lb = round(float(nox_tot[i0] - nox_tot[i0 - 1]))
        excess_lb = round(float(nox_exc[i0]))
        ax_b3.scatter([i0], [nox_tot[i0]], s=24, facecolor=ROSE, edgecolor=WHITE, lw=0.5, zorder=6)
        ax_b3.annotate(
            f"+{jump_lb} lb $\\mathrm{{NO_x}}$ jump (+{excess_lb} lb excess)",
            xy=(i0, nox_tot[i0]),
            xytext=(max(i0 - 21, 0.5), nox_tot.max() * 1.18),
            fontsize=6.0,
            fontweight="bold",
            color=ROSE_DEEP,
            arrowprops=dict(arrowstyle="->", color=ROSE, lw=0.8),
        )
    ticks_b = np.arange(0, len(xh), 8)
    ax_b3.set_xticks(ticks_b, [f"{int(duck_df['hour_lst'].iloc[t]):02d}:00" for t in ticks_b], fontsize=6.5)
    ax_b3.set_xlim(-0.5, len(xh) - 0.5)
    ax_b3.set_ylim(0, nox_tot.max() * 1.34)
    ax_b3.set_ylabel("Stack $\\mathrm{NO_x}$\n(lb/h)", fontsize=7.0)
    ax_b3.set_xlabel("Plant local standard time (LST)", fontsize=7.1)
    ax_b3.legend(
        handles=[
            Patch(facecolor=FJORD_TINT, edgecolor=FJORD_MID, lw=0.9, label="Steady baseline"),
            Patch(facecolor=tint(ROSE, 0.48), edgecolor=ROSE, lw=0.9, label="Startup excess"),
        ],
        frameon=False,
        fontsize=5.9,
        loc="upper right",
        ncol=2,
        columnspacing=0.9,
        handlelength=1.1,
    )

    qh = diu_df[diu_df["row_type"] == "quarterly_hourly"].copy()
    m_tot = int(qh[qh["entry_period"] == "morning_06_12"]["gt_reignitions"].sum())
    m_aft = int(qh[qh["entry_period"] == "morning_06_12"]["afternoon_gt_reignitions"].sum())
    o_tot = int(qh[qh["entry_period"] == "overnight_22_05"]["gt_reignitions"].sum())
    o_aft = int(qh[qh["entry_period"] == "overnight_22_05"]["afternoon_gt_reignitions"].sum())
    m_pct = 100.0 * m_aft / max(m_tot, 1)
    o_pct = 100.0 * o_aft / max(o_tot, 1)

    panel_header(fig, 0.03, 0.454, "c", "Entry and restart timing")
    ax_cL = fig.add_axes([0.095, 0.082, 0.156, 0.310])
    ax_cR = fig.add_axes([0.280, 0.082, 0.166, 0.310])
    for axc in (ax_cL, ax_cR):
        style_axis(axc, grid="x")
        axc.spines["left"].set_visible(False)

    reg_order = [
        ("S1_lt5pct", "<5% solar"),
        ("S2_5_15pct", "5–15% solar"),
        ("S3_15_25pct", "15–25% solar"),
        ("S4_ge25pct", "≥25% solar"),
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

    ax_cL.text(9.5, 3.92, "06–12\nsunrise", ha="center", fontsize=6.0, fontweight="bold", color=FJORD_DEEP)
    ax_cR.text(15.5, 3.92, "13–18\nozone", ha="center", fontsize=6.0, fontweight="bold", color=ROSE_DEEP)
    ax_cL.set_title("Turndown entry clock", fontsize=7.0, fontweight="bold", pad=3)
    ax_cR.set_title("GT restart & excess $\\mathrm{NO_x}$", fontsize=7.0, fontweight="bold", pad=3)
    for axc in (ax_cL, ax_cR):
        axc.set_xlim(0, 23)
        axc.set_ylim(-0.04, 4.25)
        axc.set_yticks([])
        axc.set_xticks([0, 6, 12, 18, 23], ["00", "06", "12", "18", "23"], fontsize=6.5)
    ax_cL.set_xlabel("Entry hour (LST)", fontsize=7.1)
    ax_cR.set_xlabel("Restart hour (LST)", fontsize=7.1)

    panel_header(fig, 0.518, 0.454, "d", "Quarterly afternoon restart shares")
    left, width = 0.618, 0.340
    ax_d_top = fig.add_axes([left, 0.244, width, 0.112])
    ax_d_bot = fig.add_axes([left, 0.082, width, 0.142], sharex=ax_d_top)

    quarters = sorted(qh["quarter"].dropna().unique())
    strata_d = [
        ("morning_06_12", "nonattainment", "Morning · Nonattain."),
        ("morning_06_12", "attainment_or_maintenance", "Morning · Attain."),
        ("overnight_22_05", "nonattainment", "Overnight · Nonattain."),
        ("overnight_22_05", "attainment_or_maintenance", "Overnight · Attain."),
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
    ax_d_top.tick_params(axis="x", bottom=False, labelbottom=False)
    for sp in ax_d_top.spines.values():
        sp.set_visible(False)
    cb_ax = fig.add_axes([left + (width - 0.215) / 2, 0.400, 0.215, 0.010])
    cb = fig.colorbar(im_d, cax=cb_ax, orientation="horizontal")
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=5.7, length=2, pad=1)
    cb.set_label("[13:00, 18:00) restart share (%)", fontsize=5.9, labelpad=1)

    style_axis(ax_d_bot, grid="y")
    xq = np.arange(len(quarters))
    for qi, qname in enumerate(quarters):
        if any(tag in qname for tag in ("Q2", "Q3")):
            ax_d_bot.axvspan(qi - 0.5, qi + 0.5, facecolor=FJORD_TINT, alpha=0.55, zorder=0)
    # Pool restart counts over ozone strata; bands show 95% Wilson intervals.
    for period, label, share, color in [
        ("morning_06_12", "Morning", m_pct, ROSE), ("overnight_22_05", "Overnight", o_pct, FJORD)
    ]:
        totals = qh[qh.entry_period.eq(period)].groupby("quarter")[
            ["afternoon_gt_reignitions", "gt_reignitions"]
        ].sum().loc[quarters]
        estimates = [
            binomtest(int(hits), int(count)) for hits, count in totals.itertuples(index=False, name=None)
        ]
        lower, upper = np.array([test.proportion_ci(method="wilson") for test in estimates]).T
        ax_d_bot.fill_between(xq, 100 * lower, 100 * upper, facecolor=color, alpha=0.25, lw=0)
        ax_d_bot.plot(xq, [100 * test.statistic for test in estimates], color=color, lw=1.45,
                      label=f"{label} ({share:.1f}%)")
    qticks = [0, 4, 8, 12, 16]
    ax_d_bot.set_xticks(qticks, [quarters[i][:4] for i in qticks], fontsize=6.3)
    ax_d_bot.set_xlim(-0.5, len(quarters) - 0.5)
    ax_d_bot.set_ylim(0, 105)
    ax_d_bot.set_ylabel("Share (%)", fontsize=7.0)
    handles_d, _ = ax_d_bot.get_legend_handles_labels()
    handles_d.append(Patch(facecolor=FJORD_TINT, edgecolor="none", label="Q2–Q3"))
    ax_d_bot.legend(
        handles=handles_d,
        frameon=False,
        fontsize=5.5,
        loc="upper center",
        ncol=3,
        columnspacing=0.8,
        handlelength=1.1,
    )

    return save_figure(fig, fig_dir / "fig1_solar_afternoon_synchronization")


def fig2(data_dir: Path, fig_dir: Path) -> list[Path]:
    """Compare part-load and consolidation costs across steam-header configurations."""
    duct = load_table(data_dir, "fig2_duct_hinge_envelopes")
    dens = load_table(data_dir, "fig2_steady_bin_density")
    part = load_table(data_dir, "fig2_partload_holding_penalty")
    dual = load_table(data_dir, "fig2_dualblock_consolidation")

    matched = dual[
        (dual["row_type"] == "plant_paired")
        & (dual["interior_dwell_h"] == 4.0)
        & (dual["support"] == "all_three_orientations")
    ]
    balanced = matched[matched["mode"] == "hardware_balanced_half_sum"][
        "split_minus_mode_heat_rate_mmbtu_per_mwh"
    ].dropna()
    pooled = matched[matched["mode"] == "consolidated_pooled"][
        "split_minus_mode_heat_rate_mmbtu_per_mwh"
    ].dropna()
    if balanced.empty or pooled.empty:
        raise ValueError(
            "Missing 4-h all_three_orientations plant_paired rows in fig2_dualblock_consolidation.csv"
        )
    balanced_mean = float(balanced.mean())
    pooled_mean = float(pooled.mean())

    fig = create_figure(width=8.2, height=6.8)

    panel_header(fig, 0.03, 0.973, "a", "Heat rate at Plant 6073")
    ax_a = fig.add_axes([0.084, 0.525, 0.385, 0.375])
    style_axis(ax_a, grid="both")

    selection = "plant_code == 6073 and block_key == 124 and online_gt_count == 2"
    envelope = duct.query(selection).sort_values("unit_load_fraction")
    spline = envelope[envelope.curve.eq("Duct-hinge spline")]
    linear = envelope[envelope.curve.eq("Linear MSG-UC")]
    limits = (58, 110)
    draw_load_envelope(ax_a, dens.query(selection), limits)
    hinge = 100 * spline.duct_hinge_load_fraction.iloc[0]
    minimum = 100 * spline.loc[spline.heat_rate_mmbtu_per_mwh.idxmin(), "unit_load_fraction"]
    ax_a.axvspan(hinge, limits[1], facecolor=ROSE_TINT, alpha=0.88, zorder=0)
    ax_a.axvline(hinge, color=ROSE, lw=1.05, ls=":", zorder=3)
    ax_a.text(hinge + 1.2, 7.42, f"Duct hinge\n({hinge:.0f}%)", fontsize=6.4, weight="bold", color=ROSE_DEEP)
    ax_a.annotate(
        f"Model min ({minimum:.0f}% hinge)",
        (minimum, spline.heat_rate_mmbtu_per_mwh.min()),
        xytext=(minimum - 3.5, 6.56),
        color=OCHRE_DEEP,
        fontsize=6.1,
        weight="bold",
        ha="right",
        arrowprops=dict(arrowstyle="->", color=OCHRE_DEEP, lw=0.7, shrinkB=3),
    )
    ax_a.plot(
        100 * spline.unit_load_fraction,
        spline.heat_rate_mmbtu_per_mwh,
        color=FJORD,
        lw=2.0,
        zorder=5,
        label="Convex duct-hinge",
    )
    ax_a.plot(
        100 * linear.unit_load_fraction,
        linear.heat_rate_mmbtu_per_mwh,
        color=ROSE,
        lw=1.55,
        ls="--",
        zorder=4,
        label="Linear MSG-UC",
    )
    ax_a.set_xlim(limits)
    ax_a.set_ylim(6.45, 7.65)
    ax_a.set_xlabel("Online GT configuration load fraction (%)", fontsize=7.4)
    ax_a.set_ylabel("Steady heat rate (MMBtu/MWh)", fontsize=7.4)
    ax_a.legend(frameon=False, fontsize=6.4, loc="upper right", bbox_to_anchor=(0.67, 0.995))

    panel_header(fig, 0.515, 0.973, "b", "Paired cost of split operation")
    ax_plants = fig.add_axes([0.556, 0.525, 0.18, 0.375])
    ax_density = fig.add_axes([0.780, 0.525, 0.170, 0.375])
    style_axis(ax_plants, grid="x")
    style_axis(ax_density, grid="x")

    paired = matched.pivot(index="plant_code", columns="mode", values="heat_rate_mmbtu_per_mwh")
    differences = (paired["1+1"] - paired.hardware_balanced_half_sum).dropna().sort_values()
    yp = np.arange(len(differences))
    ax_plants.axvline(0.0, color=CHARCOAL, lw=0.85, ls="--", zorder=2)
    for yi, difference in enumerate(differences):
        fill = FJORD_MID if difference >= 0 else ROSE_MID
        edge = FJORD_DEEP if difference >= 0 else ROSE_DEEP
        ax_plants.barh(yi, difference, height=0.62, facecolor=fill, edgecolor=edge, lw=0.5, zorder=3)
        tx = difference + 0.015 if difference >= 0 else difference - 0.015
        align = "left" if difference >= 0 else "right"
        ax_plants.text(
            tx,
            yi,
            f"{difference:+.2f}".replace("-", "−"),
            va="center",
            ha=align,
            fontsize=6.2,
            fontweight="bold",
            color=CHARCOAL,
        )
    ax_plants.set_yticks(yp, [f"#{int(code)}" for code in differences.index], fontsize=6.1, color=CHARCOAL)
    ax_plants.set_xlim(-0.24, 0.53)
    ax_plants.set_xlabel("1+1 − Balanced\n(MMBtu/MWh)", fontsize=6.9)

    boot = dual[(dual["row_type"] == "plant_paired_bootstrap") & (dual["interior_dwell_h"] == 4.0)].copy()
    ax_density.axvline(0, color=CHARCOAL, lw=0.85, ls="--", zorder=2)
    for mode, label, estimate, base, color in [
        ("consolidated_pooled", "Pooled", pooled_mean, 0.66, FJORD_MID),
        ("hardware_balanced_half_sum", "Balanced", balanced_mean, 0.12, FJORD_DEEP),
    ]:
        draws = boot.loc[boot["mode"].eq(mode), "split_minus_mode_heat_rate_mmbtu_per_mwh"].dropna()
        _, low, high = draw_halfeye_horizontal(
            ax_density, draws, y_base=base, height=0.20, color=color, clip_lower=0.0
        )
        ax_density.text(
            0.024,
            base + 0.45,
            f"{label} 2+0/0+2\n{estimate:+.3f} [{low:+.2f}, {high:+.2f}]",
            fontsize=6.3,
            weight="bold",
            linespacing=1.3,
            color=FJORD if label == "Pooled" else color,
            va="top",
        )
    ax_density.set_yticks([])
    ax_density.spines["left"].set_visible(False)
    ax_density.set_ylim(-0.02, 1.18)
    ax_density.set_xlim(-0.02, 0.42)
    ax_density.set_xlabel("2+0 fuel dividend [95% CI]\n(MMBtu/MWh)", fontsize=6.9)
    for axis in (ax_plants, ax_density):
        axis.xaxis.set_label_coords(0.5, -0.085)

    panel_header(fig, 0.03, 0.436, "c", "Part-load holding penalty")
    ax_c1 = fig.add_axes([0.084, 0.085, 0.375, 0.292])
    style_axis(ax_c1, grid="both")
    ax_c1.axvspan(34, 50, facecolor=ROSE_TINT, alpha=0.85, zorder=0)
    ax_c1.axvline(50, color=ROSE, lw=0.9, ls=":")
    ax_c1.text(
        47.0,
        6.72,
        "Sub-50%\nBrayton\npenalty",
        fontsize=6.0,
        fontweight="bold",
        color=ROSE_DEEP,
        ha="right",
        va="bottom",
    )

    observed = part[
        part["median_unit_load_fraction"].between(0.34, 1.02)
        & part["median_heat_rate_mmbtu_per_mwh"].between(6.0, 14.0)
    ].copy()
    observed["unit_load_bin"] = (np.floor(observed["median_unit_load_fraction"] * 20.0) / 20.0 + 0.025).round(
        3
    )
    for count, color, line, label in [
        (1, FJORD_DEEP, "-", "1 GT online"),
        (2, FJORD_MID, "--", "2 GTs online"),
        (3, SLATE, "-.", "3 GTs online"),
    ]:
        group = observed[observed["online_gt_count"] == count]
        if group.empty:
            continue
        summary = group.groupby("unit_load_bin", as_index=False).agg(
            n=("median_heat_rate_mmbtu_per_mwh", "count"),
            heat_rate_median=("median_heat_rate_mmbtu_per_mwh", "median"),
            heat_rate_q25=("median_heat_rate_mmbtu_per_mwh", lambda s: float(np.quantile(s, 0.25))),
            heat_rate_q75=("median_heat_rate_mmbtu_per_mwh", lambda s: float(np.quantile(s, 0.75))),
        )
        summary = summary[summary["n"] >= 3].sort_values("unit_load_bin")
        ux = summary["unit_load_bin"].to_numpy() * 100.0
        med = summary["heat_rate_median"].to_numpy()
        lo = summary["heat_rate_q25"].to_numpy()
        hi = summary["heat_rate_q75"].to_numpy()
        ax_c1.fill_between(ux, lo, hi, facecolor=tint(color, 0.16), edgecolor="none")
        ax_c1.plot(ux, med, color=color, lw=1.7, ls=line, label=label)
    handles, _ = ax_c1.get_legend_handles_labels()
    ax_c1.legend(
        handles=[*handles, Patch(facecolor=tint(SLATE, 0.16), label="IQR")],
        frameon=False,
        fontsize=6.5,
        loc="upper right",
    )
    ax_c1.set_xlim(34, 102)
    ax_c1.set_ylim(6.5, 12.1)
    ax_c1.set_xlabel("Per-online-GT load fraction (%)", fontsize=7.4)
    ax_c1.set_ylabel("Fleet median heat rate (MMBtu/MWh)", fontsize=7.3)

    panel_header(fig, 0.515, 0.436, "d", "Spinning-reserve breakeven")
    ax_c2 = fig.add_axes([0.548, 0.085, 0.355, 0.292])
    style_axis(ax_c2, grid="none")
    gas_grid = np.linspace(2.5, 8.0, 130)
    mw_grid = np.linspace(260.0, 560.0, 130)
    GG, MM = np.meshgrid(gas_grid, mw_grid)
    breakeven_res = (balanced_mean * MM * GG) / 95.0
    cf = ax_c2.contourf(GG, MM, breakeven_res, levels=np.arange(0, 10), cmap=CMAP_FJORD)
    cs = ax_c2.contour(GG, MM, breakeven_res, levels=[2, 4, 6], colors=CHARCOAL, linewidths=0.75)
    clbls_c2 = ax_c2.clabel(
        cs,
        fmt="USD %d/MWh",
        fontsize=5.8,
        inline=True,
        inline_spacing=3,
        manual=[(3.15, 362), (5.35, 412), (7.05, 455)],
    )
    for t_lbl in clbls_c2:
        if "6" in t_lbl.get_text():
            t_lbl.set_color(WHITE)
            t_lbl.set_fontweight("bold")
            t_lbl.set_path_effects([pe.withStroke(linewidth=1.1, foreground=FJORD_DEEP)])
        else:
            t_lbl.set_color(CHARCOAL)
    cb2 = fig.colorbar(cf, ax=ax_c2, pad=0.025, fraction=0.048)
    cb2.set_ticks([0, 2, 4, 6, 8])
    cb2.outline.set_linewidth(0.45)
    cb2.ax.tick_params(labelsize=6.2)
    cb2.set_label("Breakeven R10 reserve (USD/MWh)", fontsize=6.6)
    ax_c2.set_xlim(2.5, 8.0)
    ax_c2.set_xlabel("Natural gas price (USD/MMBtu)", fontsize=7.4)
    ax_c2.set_ylabel("Dual-block output (MW)", fontsize=7.4)

    return save_figure(fig, fig_dir / "fig2_configuration_holding_synergy")


def fig3(data_dir: Path, fig_dir: Path) -> list[Path]:
    """Relate cooling time to restart emissions and matched dispatch outcomes."""
    anatomy = load_table(data_dir, "fig3_matched_episode_anatomy")
    cool_fe = load_table(data_dir, "fig3_empirical_cooling_fe")
    pairs = load_table(data_dir, "fig3_matched_pairs_all")

    fig = create_figure(width=8.3, height=7.9)

    panel_header(fig, 0.03, 0.974, "a", "Emissions across a matched trough")
    ax_a1 = fig.add_axes([0.085, 0.747, 0.330, 0.147])
    ax_a2 = fig.add_axes([0.085, 0.553, 0.330, 0.15])
    style_axis(ax_a1, grid="both")
    style_axis(ax_a2, grid="both")

    pair_id = anatomy.loc[anatomy.plant_code.eq(55322), "pair_id"].iloc[0]
    episode = anatomy[anatomy.pair_id.eq(pair_id)]
    keep = episode[episode["dispatch"].str.contains("Keep", case=False)].set_index("hours_from_entry")
    shutdown = episode[~episode["dispatch"].str.contains("Keep", case=False)].set_index("hours_from_entry")
    hours = sorted(set(keep.index) & set(shutdown.index))
    th = np.array(hours, dtype=float)
    co2_col = (
        "cumulative_load_adjusted_co2_metric_ton"
        if "cumulative_load_adjusted_co2_metric_ton" in episode.columns
        else "cumulative_co2_metric_ton"
    )
    nox_col = (
        "cumulative_load_adjusted_nox_lb"
        if "cumulative_load_adjusted_nox_lb" in episode.columns
        else "cumulative_nox_lb"
    )
    d_co2 = (shutdown.loc[hours, co2_col] - keep.loc[hours, co2_col]).to_numpy()
    d_nox = (shutdown.loc[hours, nox_col] - keep.loc[hours, nox_col]).to_numpy()
    duration = int(episode["duration_h"].iloc[0])

    for ax_sub in (ax_a1, ax_a2):
        ax_sub.axvspan(0, duration - 0.5, facecolor=FJORD_TINT, alpha=0.85, zorder=0)
        if "hour_lst" in shutdown.columns:
            for h_rel in hours:
                hr_v = shutdown.loc[h_rel, "hour_lst"]
                hr_int = int(hr_v.iloc[0]) if isinstance(hr_v, pd.Series) else int(hr_v)
                if 13 <= hr_int <= 17 and h_rel >= duration - 1:
                    ax_sub.axvspan(h_rel - 0.5, h_rel + 0.5, facecolor=ROSE_TINT, alpha=0.95, zorder=0)
        ax_sub.axhline(0, color=CHARCOAL, lw=0.70, ls=":")

    ax_a1.fill_between(th, np.minimum(d_co2, 0), 0, facecolor=tint(FJORD, 0.28), edgecolor="none", zorder=2)
    ax_a1.plot(th, d_co2, color=FJORD_DEEP, lw=1.85, zorder=4)
    ax_a1.legend(
        handles=[
            Patch(facecolor=fill, edgecolor=MIST, lw=0.5, label=name)
            for fill, name in [(FJORD_TINT, "Trough"), (ROSE_TINT, "Restart")]
        ],
        frameon=False,
        ncol=2,
        loc="lower left",
        bbox_to_anchor=(0, 1.00),
        fontsize=6.4,
    )
    ax_a1.text(
        0.03,
        0.12,
        f"Minimum {d_co2.min():.1f} t\nFinal {d_co2[-1]:.1f} t".replace("-", "−"),
        transform=ax_a1.transAxes,
        fontsize=6.4,
        color=FJORD_DEEP,
    )
    ax_a1.text(
        0.98,
        0.90,
        "Plant 55322",
        transform=ax_a1.transAxes,
        ha="right",
        va="top",
        fontsize=6.8,
        color=SLATE_DARK,
    )
    ax_a1.set_xticks([])
    ax_a1.set_ylabel(r"Cum. $\Delta\mathrm{CO_2}$ (t)", fontsize=6.9, color=FJORD_DEEP)

    ax_a2.fill_between(th, 0, np.maximum(d_nox, 0), facecolor=tint(ROSE, 0.34), edgecolor="none", zorder=2)
    ax_a2.plot(th, d_nox, color=ROSE, lw=1.85, zorder=4)
    ax_a2.text(
        4.7,
        max(d_nox.max() * 0.62, 20),
        f"13:00–14:00 restart\n({d_nox[-1]:+.1f} lb final)",
        fontsize=5.7,
        fontweight="bold",
        color=ROSE_DEEP,
        ha="right",
    )
    ax_a2.set_ylabel(r"Cum. $\Delta\mathrm{NO_x}$ (lb)", fontsize=6.9, color=ROSE_DEEP)
    ax_a2.set_xlabel(r"Hours from trough entry ($t_0 = 0$)", fontsize=7.2)

    panel_header(fig, 0.505, 0.974, "b", "Cooling and restart costs")
    ax_b_top = fig.add_axes([0.556, 0.742, 0.406, 0.145])
    ax_b_bot = fig.add_axes([0.556, 0.553, 0.406, 0.148], sharex=ax_b_top)
    bands = cool_fe[cool_fe.row_type.eq("within_block_fe_band") & cool_fe.min_events_per_block_band.eq(3)]
    curves = cool_fe[cool_fe.row_type.eq("within_block_continuous_curve")]
    band_order = ["1-4", "5-8", "9-18", "19-36", "37-72", "73+"]
    ages = np.array([2.5, 6.5, 13.5, 27.5, 54.5, 84.0])
    transitions = [
        ("within_block_1_to_2", ROSE, "o", "-", "Within-block 1→2"),
        ("0_to_1_without_observed_active_sibling", FJORD, "s", "--", "Solo block 0→1"),
        ("cross_block_0_to_1", OCHRE_DEEP, "D", ":", "Cross-block 0→1 (active sibling)"),
    ]
    offsets = (-1.15, 0.0, +1.15)
    for axis, outcome in [(ax_b_top, "heat_mmbtu"), (ax_b_bot, "nox_lb")]:
        style_axis(axis, grid="both")
        axis.axhline(0, color=SLATE, lw=0.6, zorder=1)
        for dx, (transition, color, marker, line, _) in zip(offsets, transitions):
            estimates = bands[bands.comparison.eq(transition)].set_index("cooling_band").loc[band_order]
            median = estimates["median_within_delta_" + outcome]
            lo, hi = estimates["delta_ci_low_" + outcome], estimates["delta_ci_high_" + outcome]
            axis.vlines(ages + dx, lo, hi, color=color, lw=1.15, alpha=0.85, zorder=4)
            axis.scatter(
                ages + dx, median, s=8 if marker == "D" else 11, marker=marker,
                facecolor=color, edgecolor=WHITE, lw=0.4, zorder=5,
            )
            if transition == "cross_block_0_to_1":
                axis.plot(ages + dx, median, color=color, lw=0.95, ls=line, zorder=3)
                continue
            # Anchor the continuous curve at the hot-band midpoint.
            curve = curves[curves.comparison.eq(transition) & curves.tau_off_h.ge(ages[0])].sort_values(
                "tau_off_h"
            )
            fit = curve.iloc[0]
            start = fit["c0_" + outcome] + sum(
                fit[f"c_{mode}_{outcome}"] * (1 - np.exp(-ages[0] / fit[f"tau_{mode}_h_{outcome}"]))
                for mode in ("fast", "slow")
            )
            axis.plot(
                np.r_[ages[0], curve.tau_off_h],
                np.r_[start, curve["within_delta_" + outcome]],
                color=color,
                lw=1.15,
                alpha=0.82,
                ls=line,
            )

    ax_b_top.tick_params(axis="x", labelbottom=False)
    ax_b_top.set_xlim(0, 96)
    ax_b_bot.set_xticks([0, 12, 24, 36, 48, 60, 72, 84, 96])
    ax_b_top.set_ylabel(r"$\Delta$Heat (MMBtu)", fontsize=6.8)
    ax_b_bot.set_ylabel(r"$\Delta\mathrm{NO_x}$ (lb)", fontsize=6.8)
    ax_b_bot.set_xlabel(r"Offline age $\tau_{\mathrm{off}}$ (h)", fontsize=6.9)
    handles = [
        Line2D([], [], color=color, marker=marker, ls=line, lw=1, ms=3.8, label=label)
        for _, color, marker, line, label in transitions
    ]
    ax_b_top.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.18),
        ncol=3,
        fontsize=6.05,
        columnspacing=0.95,
        handletextpad=0.35,
        frameon=False,
    )
    ax_b_top.text(
        0.5,
        1.035,
        "Points/95% CI: block-FE medians · Curves: OLS means (τ ≥ 2.5 h) · Dotted: cross-block",
        ha="center",
        va="bottom",
        transform=ax_b_top.transAxes,
        fontsize=5.8,
        color=SLATE_DARK,
    )

    n_conf_all = pairs.quadrant.eq("co2_savings_nox_penalty").sum()
    n_dual_all = pairs.quadrant.eq("dual_win").sum()
    panel_header(fig, 0.03, 0.458, "c", "Paired emissions by cohort")
    ax_c = fig.add_axes([0.088, 0.088, 0.340, 0.282])
    ax_c_top = fig.add_axes([0.088, 0.374, 0.340, 0.036])
    ax_c_rt = fig.add_axes([0.432, 0.088, 0.034, 0.282])
    style_axis(ax_c, grid="both")

    historical = pairs[pairs.cohort.eq("historical")]
    x_all = historical["delta_co2_metric_ton"].to_numpy(dtype=float)
    y_all = historical["delta_nox_lb"].to_numpy(dtype=float)
    ax_c.axhspan(0, 480, xmin=0.0, xmax=0.5, facecolor=ROSE_TINT, alpha=0.80, zorder=0)
    ax_c.axhspan(-590, 0, xmin=0.0, xmax=0.5, facecolor=FJORD_TINT, alpha=0.80, zorder=0)
    ax_c.axhline(0, color=CHARCOAL, lw=0.8, ls="--", zorder=3)
    ax_c.axvline(0, color=CHARCOAL, lw=0.8, ls="--", zorder=3)

    kde2 = gaussian_kde(np.vstack([x_all, y_all]), bw_method=0.28)
    xg, yg = np.meshgrid(np.linspace(-400, 400, 140), np.linspace(-590, 480, 140))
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
    ax_c_top.legend(
        handles=[
            Patch(facecolor=FJORD_ICE, label="2022–2025 KDE"),
            Line2D([], [], ls="", marker="o", markersize=4, color=ROSE, label="2026Q1–Q3 episodes"),
        ],
        frameon=False,
        fontsize=6.0,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.96),
    )
    ax_c.text(
        -380,
        365,
        f"Conflict (n={n_conf_all})\n−$\\mathrm{{CO_2}}$, +$\\mathrm{{NO_x}}$",
        fontsize=5.9,
        fontweight="bold",
        color=ROSE_DEEP,
    )
    ax_c.text(
        -384,
        -415,
        f"Dual-win (n={n_dual_all})\n−$\\mathrm{{CO_2}}$, −$\\mathrm{{NO_x}}$",
        fontsize=5.9,
        fontweight="bold",
        color=FJORD_DEEP,
        va="top",
        zorder=8,
    )
    penalty_count = pairs.delta_co2_metric_ton.gt(0).sum()
    ax_c.text(
        380, 421, rf"+$\mathrm{{CO_2}}$ penalty (n={penalty_count})", ha="right", fontsize=6.2, color=SLATE
    )
    ax_c.set_xlim(-400, 400)
    ax_c.set_ylim(-590, 480)
    ax_c.set_xlabel(r"Matched $\Delta\mathrm{CO_2}$ ($S - K$, metric tonnes)", fontsize=7.2)
    ax_c.set_ylabel(r"Matched $\Delta\mathrm{NO_x}$ ($S - K$, lb)", fontsize=7.2)

    xs_m = np.linspace(-400, 400, 220)
    ax_c_top.fill_between(xs_m, 0, gaussian_kde(x_all)(xs_m), facecolor=FJORD_TINT, edgecolor=FJORD, lw=0.85)
    ax_c_top.axvline(0, color=CHARCOAL, lw=0.65, ls="--")
    ax_c_top.set_xlim(-400, 400)
    ax_c_top.set_axis_off()

    ys_m = np.linspace(-590, 480, 220)
    ax_c_rt.fill_betweenx(ys_m, 0, gaussian_kde(y_all)(ys_m), facecolor=ROSE_TINT, edgecolor=ROSE, lw=0.85)
    ax_c_rt.axhline(0, color=CHARCOAL, lw=0.65, ls="--")
    ax_c_rt.set_ylim(-590, 480)
    ax_c_rt.set_axis_off()

    panel_header(fig, 0.505, 0.458, "d", "Conflict by trough duration")
    ax_d_top = fig.add_axes([0.588, 0.214, 0.374, 0.168])
    ax_d_bot = fig.add_axes([0.588, 0.088, 0.374, 0.092])
    style_axis(ax_d_top, grid="y")
    style_axis(ax_d_bot, grid="x")

    bins_d = [
        (2, 3, "2–3 h"),
        (4, 5, "4–5 h"),
        (6, 8, "6–8 h"),
        (9, 12, "9–12 h"),
        (13, 99, "13+ h"),
    ]
    xb = np.arange(len(bins_d), dtype=float)
    sh_dual, sh_conf, n_bins = [], [], []
    for lower, upper, _ in bins_d:
        outcomes = pairs.loc[pairs.duration_h.between(lower, upper), "quadrant"]
        n_bins.append(len(outcomes))
        sh_dual.append(100 * outcomes.eq("dual_win").mean())
        sh_conf.append(100 * outcomes.eq("co2_savings_nox_penalty").mean())

    xb_pad = np.array([-0.36, *xb, len(bins_d) - 1 + 0.36])
    dual_pad = np.array([sh_dual[0], *sh_dual, sh_dual[-1]])
    conf_pad = np.array([sh_conf[0], *sh_conf, sh_conf[-1]])
    xf = np.linspace(-0.36, len(bins_d) - 1 + 0.36, 220)
    y_dual = np.interp(xf, xb_pad, dual_pad)
    y_conf = np.interp(xf, xb_pad, conf_pad)

    ax_d_top.fill_between(
        xf, 0, y_dual, facecolor=FJORD, alpha=0.88, edgecolor=WHITE, lw=0.6, label="Dual-win (−C, −N)"
    )
    ax_d_top.fill_between(
        xf,
        y_dual,
        y_dual + y_conf,
        facecolor=ROSE,
        alpha=0.88,
        edgecolor=WHITE,
        lw=0.6,
        label="Conflict (−C, +N)",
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
        ax_d_top.vlines(bi, 0, 100, color=WHITE, lw=0.65, alpha=0.7, zorder=2)
        ax_d_top.text(bi, 102.0, f"n={n_bins[bi]}", ha="center", va="bottom", fontsize=5.5, color=MUTE)
        if sh_conf[bi] >= 14:
            ax_d_top.text(
                bi,
                sh_dual[bi] + 0.5 * sh_conf[bi],
                f"{sh_conf[bi]:.0f}%",
                ha="center",
                va="center",
                fontsize=6.1,
                fontweight="bold",
                color=WHITE,
                zorder=5,
                path_effects=[pe.withStroke(linewidth=1.5, foreground=ROSE)],
            )
        if sh_dual[bi] >= 14:
            ax_d_top.text(
                bi,
                0.5 * sh_dual[bi],
                f"{sh_dual[bi]:.0f}%",
                ha="center",
                va="center",
                fontsize=5.9,
                fontweight="bold",
                color=WHITE,
                zorder=5,
                path_effects=[pe.withStroke(linewidth=1.5, foreground=FJORD)],
            )

    ax_d_top.set_xlim(-0.44, len(bins_d) - 0.56)
    ax_d_top.set_ylim(0, 114)
    ax_d_top.set_xticks(xb, [b[2] for b in bins_d], fontsize=6.6)
    ax_d_top.set_ylabel("All-cohort share (%)", fontsize=6.9)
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

    troughs = pairs[pairs.duration_h.between(6, 8)]
    solar = troughs[troughs.entry_period.eq("morning_06_12") & troughs.solar_regime.eq("S4_ge25pct")]
    sub_rows = []
    for label, group in [
        (f"All {len(pairs)} pairs", pairs),
        (f"6–8 h (all {len(troughs)})", troughs),
        ("6–8 h morning (≥25% solar)", solar),
    ]:
        conflict = group.quadrant.eq("co2_savings_nox_penalty")
        dual = group.quadrant.eq("dual_win")
        sub_rows.append((label, 100 * conflict.mean(), 100 * dual.mean(), f"{conflict.sum()}/{len(group)}"))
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
    ax_d_bot.set_xlabel("Cohort share (%)", fontsize=6.8)
    ax_d_bot.spines["top"].set_visible(False)
    ax_d_bot.spines["right"].set_visible(False)

    return save_figure(fig, fig_dir / "fig3_transition_memory_and_quadrants")


def _header_trains(ax):
    """Draw dual- and single-header steam layouts with twin-block hairlines."""
    dotted = (0, (2.2, 2.0))
    dashed = (0, (2.8, 2.0))

    def train_unit(y_mid, active, accent, tint_fill):
        h = 10.6
        y0 = y_mid - h / 2
        if active:
            ax.add_patch(Rectangle((6, y0), 21, h, fc=accent, ec=accent, lw=0.75, zorder=3))
            ax.plot([27, 29.5], [y_mid, y_mid], color=accent, lw=1.2, zorder=2)
            ax.add_patch(Rectangle((29.5, y0), 48.5, h, fc=tint_fill, ec=accent, lw=0.75, zorder=2))
            ax.text(16.5, y_mid, "CT", ha="center", va="center", fontsize=6.0, weight="bold", color=WHITE, zorder=4)
            ax.text(53.8, y_mid, "HRSG", ha="center", va="center", fontsize=6.0, weight="bold", color=accent, zorder=4)
        else:
            ax.add_patch(Rectangle((6, y0), 21, h, fc=WHITE, ec=MIST, lw=0.7, ls=dashed, zorder=2))
            ax.plot([27, 29.5], [y_mid, y_mid], color=MIST, lw=0.8, zorder=1)
            ax.add_patch(Rectangle((29.5, y0), 48.5, h, fc=WHITE, ec=MIST, lw=0.7, ls=dashed, zorder=2))
            ax.text(16.5, y_mid, "CT", ha="center", va="center", fontsize=5.8, color=SLATE, zorder=3)
            ax.text(53.8, y_mid, "HRSG", ha="center", va="center", fontsize=5.8, color=SLATE, zorder=3)

    def st_wedge(y_mid, fill, edge, text_color, lw=0.85, ls="-"):
        ax.add_patch(
            Polygon(
                [(104, y_mid - 5.6), (125, y_mid - 9.0), (125, y_mid + 9.0), (104, y_mid + 5.6)],
                closed=True,
                fc=fill,
                ec=edge,
                lw=lw,
                ls=ls,
                zorder=3,
            )
        )
        ax.text(115.2, y_mid, "ST", ha="center", va="center", fontsize=6.1, weight="bold", color=text_color, zorder=4)

    ax.text(2, 146.5, "Dual header 2×(2×1) · 2+0", va="center", fontsize=7.2, weight="bold", color=FJORD_DEEP)

    ya = 123.0
    ax.plot([2.2, 2.2], [ya - 13.0, ya + 13.0], color=FJORD_DEEP, lw=1.8, solid_capstyle="butt", zorder=3)
    train_unit(ya + 7.6, True, FJORD_DEEP, tint(FJORD_TINT, 0.55))
    train_unit(ya - 7.6, True, FJORD_DEEP, tint(FJORD_TINT, 0.55))
    for lvl in (ya + 7.6, ya - 7.6):
        ax.plot([78, 89, 89], [lvl, lvl, ya], color=FJORD_DEEP, lw=1.35, solid_capstyle="butt", zorder=2)
    ax.plot([89, 104], [ya, ya], color=FJORD_DEEP, lw=1.45, solid_capstyle="butt", zorder=2)
    st_wedge(ya, FJORD_DEEP, FJORD_DEEP, WHITE)
    ax.text(131, ya + 4.2, "Block A · 2 GTs", va="center", fontsize=6.6, weight="bold", color=FJORD_DEEP)
    ax.text(131, ya - 4.6, "Full admission", va="center", fontsize=6.0, color=SLATE_DARK)

    yb = 78.5
    ax.plot([2.2, 2.2], [yb - 13.0, yb + 13.0], color=MIST, lw=1.4, solid_capstyle="butt", zorder=3)
    train_unit(yb + 7.6, False, FJORD_DEEP, FJORD_TINT)
    train_unit(yb - 7.6, False, FJORD_DEEP, FJORD_TINT)
    for lvl in (yb + 7.6, yb - 7.6):
        ax.plot([78, 89, 89], [lvl, lvl, yb], color=MIST, lw=0.85, zorder=2)
    ax.plot([89, 104], [yb, yb], color=MIST, lw=0.85, zorder=2)
    st_wedge(yb, WHITE, MIST, SLATE, lw=0.75, ls=dashed)
    ax.text(131, yb + 4.2, "Block B · 0 GTs", va="center", fontsize=6.6, weight="bold", color=SLATE_DARK)
    ax.text(131, yb - 4.6, "Warm standby", va="center", fontsize=6.0, color=SLATE_DARK)

    ax.annotate(
        "",
        (96.5, yb + 2.0),
        (96.5, ya - 2.0),
        arrowprops=dict(
            arrowstyle="-|>", color=OCHRE_DEEP, ls=dotted, lw=0.95, mutation_scale=7.0, shrinkA=0, shrinkB=0
        ),
        zorder=5,
    )
    ax.text(102, 100.8, "Aux. steam (inferred)", va="center", fontsize=5.8, color=OCHRE_DEEP)

    ax.text(2, 47.0, "Single header 2×1", va="center", fontsize=7.2, weight="bold", color=ROSE_DEEP)
    ys = 23.0
    ax.plot([2.2, 2.2], [ys - 13.0, ys + 13.0], color=ROSE_DEEP, lw=1.8, solid_capstyle="butt", zorder=3)
    train_unit(ys + 7.6, True, ROSE_DEEP, tint(ROSE_TINT, 0.65))
    train_unit(ys - 7.6, False, ROSE_DEEP, ROSE_TINT)
    ax.plot([78, 89, 89], [ys + 7.6, ys + 7.6, ys], color=ROSE_DEEP, lw=1.35, solid_capstyle="butt", zorder=2)
    ax.plot([78, 89, 89], [ys - 7.6, ys - 7.6, ys], color=MIST, lw=0.8, solid_capstyle="butt", zorder=1)
    ax.plot([89, 104], [ys, ys], color=ROSE_DEEP, lw=1.45, solid_capstyle="butt", zorder=2)
    st_wedge(ys, tint(ROSE_TINT, 0.70), ROSE_DEEP, ROSE_DEEP, lw=0.85)
    ax.text(131, ys + 4.2, "1 GT online", va="center", fontsize=6.6, weight="bold", color=ROSE_DEEP)
    ax.text(131, ys - 4.6, "Part-load locked", va="center", fontsize=6.0, color=SLATE_DARK)


def _equivgrey_flow(ax):
    """Draw an open horizontal signal-flow spine for EquivGrey-Net and MILP dispatch."""

    def arrow(start, end, color=SLATE, lw=0.85, size=5.8, style="-|>"):
        ax.annotate(
            "",
            end,
            start,
            arrowprops=dict(arrowstyle=style, color=color, lw=lw, mutation_scale=size, shrinkA=0, shrinkB=0),
            zorder=4,
        )

    def bezier(p0, p3, color, lw=0.95):
        mid = 0.5 * (p0[0] + p3[0])
        verts = [p0, (mid, p0[1]), (mid, p3[1]), p3]
        codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]
        ax.add_patch(PathPatch(MplPath(verts, codes), fc="none", ec=color, lw=lw, zorder=2))

    def rail(x, y, w, h, fill, accent, lw=2.2):
        ax.add_patch(Rectangle((x, y), w, h, fc=fill, ec="none", zorder=1))
        ax.plot([x, x], [y, y + h], color=accent, lw=lw, solid_capstyle="butt", zorder=3)

    ym = 80.0
    ax.text(226, ym + 5.8, "State", fontsize=6.9, weight="bold", color=FJORD_DEEP, ha="center", va="center")
    ax.text(226, ym - 6.2, r"$(k,\,G,\,\tau_{\mathrm{off}})$", fontsize=6.2, color=SLATE_DARK, ha="center", va="center")
    arrow((243, ym), (255, ym), color=FJORD_DEEP, lw=0.9, size=6.0)

    rail(255, 91, 40, 15.5, tint(FJORD_TINT, 0.55), FJORD_DEEP, lw=2.0)
    ax.text(276, 98.8, "Block A", fontsize=6.5, weight="bold", color=FJORD_DEEP, ha="center", va="center", zorder=3)
    rail(255, 53.5, 40, 15.5, tint(FJORD_TINT, 0.55), FJORD_DEEP, lw=2.0)
    ax.text(276, 61.2, "Block B", fontsize=6.5, weight="bold", color=FJORD_DEEP, ha="center", va="center", zorder=3)
    arrow((268, 70.8), (268, 89.2), color=FJORD_DEEP, lw=0.85, size=5.2, style="<->")
    ax.text(282, ym, r"$\mathcal{S}_2$", fontsize=7.6, color=FJORD_DEEP, ha="center", va="center", zorder=3)

    bezier((295, ym), (314, 114), FJORD_DEEP, lw=1.0)
    bezier((295, ym), (314, 46), OCHRE_DEEP, lw=1.0)

    rail(314, 92, 100, 44, tint(FJORD_TINT, 0.42), FJORD_DEEP, lw=2.3)
    ax.text(321, 124.5, "Physical backbone", fontsize=7.0, weight="bold", color=FJORD_DEEP, ha="left", va="center")
    ax.text(
        321, 112.0, r"Convex heat/$\mathrm{CO_2}$ · 95% hinge", fontsize=5.9, color=CHARCOAL, ha="left", va="center"
    )
    ax.text(
        321, 100.0, r"Dual memory · $\tau = 8,\,36\;\mathrm{h}$", fontsize=5.9, color=SLATE_DARK, ha="left", va="center"
    )

    rail(314, 24, 100, 44, tint(OCHRE_TINT, 0.45), OCHRE_DEEP, lw=2.3)
    ax.text(321, 56.5, "Orthogonal residual", fontsize=7.0, weight="bold", color=OCHRE_DEEP, ha="left", va="center")
    ax.text(321, 44.0, "Weighted-QR complement", fontsize=5.9, color=CHARCOAL, ha="left", va="center")
    ax.text(321, 32.0, "Decoupled from steady slope", fontsize=5.8, color=SLATE_DARK, ha="left", va="center")

    bezier((414, 114), (432, ym), FJORD_DEEP, lw=0.95)
    bezier((414, 46), (432, ym), OCHRE_DEEP, lw=0.95)
    ax.add_patch(Circle((437.5, ym), 5.6, fc=WHITE, ec=FJORD_DEEP, lw=0.95, zorder=3))
    ax.plot(437.5, ym, "+", ms=5.8, mew=1.05, color=FJORD_DEEP, zorder=4)
    arrow((443.5, ym), (453, ym), color=FJORD_DEEP, lw=0.9, size=5.8)

    rail(452, 59, 50, 42, SURFACE, FJORD_DEEP, lw=2.2)
    ax.text(457, 90.0, "Smooth rates", fontsize=6.5, weight="bold", color=FJORD_DEEP, ha="left", va="center")
    ax.text(457, 77.5, r"$\sigma_+$ positive link", fontsize=5.8, color=CHARCOAL, ha="left", va="center")
    ax.text(
        457, 66.5, r"Heat, $\mathrm{CO_2}$, $\mathrm{NO_x}$", fontsize=5.7, color=SLATE_DARK, ha="left", va="center"
    )

    arrow((502, ym), (511, ym), color=CHARCOAL, lw=0.9, size=5.8)

    rail(511, 59, 56, 42, SURFACE, CHARCOAL, lw=2.2)
    ax.text(516, 90.0, "Epigraph MILP", fontsize=6.5, weight="bold", color=CHARCOAL, ha="left", va="center")
    ax.text(516, 77.5, r"$\mathrm{NO_x}$ GCM cuts", fontsize=5.8, color=CHARCOAL, ha="left", va="center")
    ax.text(516, 66.5, "24-h full replay", fontsize=5.7, color=SLATE_DARK, ha="left", va="center")


def _architecture_panel(fig):
    """Render header layouts and the EquivGrey-Net architecture on an open canvas."""
    ax = fig.add_axes([0.03, 0.682, 0.94, 0.278])
    ax.set(xlim=(0, 568), ylim=(0, 173), aspect="equal")
    ax.set_axis_off()
    for left, title in [(2, "Steam-header topologies"), (214, "EquivGrey-Net architecture")]:
        ax.text(left, 163, title, va="center", color=FJORD_DEEP, fontsize=8.4, weight="bold")
    _header_trains(ax)
    _equivgrey_flow(ax)


def _label_regimes(ax, codes, labels, colors):
    """Label contiguous decisions with enough space around their center."""
    for code, (name, color) in enumerate(zip(labels, colors)):
        regions, count = connected_components(codes == code)
        for region in range(1, count + 1):
            rows, cols = np.nonzero(regions == region)
            if len(cols) < 4:
                continue
            x, y = np.median(cols), np.median(rows)
            half_width = 2.5 if name == "1 GT online" else 1
            left, right = round(x - half_width), round(x + half_width)
            if left < 0 or right >= codes.shape[1]:
                continue
            if not np.all(regions[round(y), left:right + 1] == region):
                continue
            ink = CHARCOAL if color in (MIST, FJORD_ICE, ROSE_BLUSH) else WHITE
            ax.text(x, y, name, color=ink, ha="center", va="center", fontsize=6.9, weight="bold")


def fig4(data_dir: Path, fig_dir: Path) -> list[Path]:
    """Show header topology, commitment, and the cost of proportional loading."""
    commitments = load_table(data_dir, "fig4_multipath_crossover")
    surface = load_table(data_dir, "fig4_continuous_load_sharing_surface")
    sweep = load_table(data_dir, "fig4_steady_sweep_plant10682")
    fig = create_figure(width=8.4, height=8.65)
    panel_header(fig, 0.03, 0.983, "a", "Steam headers and model architecture")
    _architecture_panel(fig)

    panel_header(fig, 0.03, 0.657, "b", "Load sweep and commitment regimes")
    heat = fig.add_axes([0.094, 0.477, 0.16, 0.122])
    slope = fig.add_axes([0.094, 0.385, 0.16, 0.074], sharex=heat)
    u = sweep.load_fraction.to_numpy()
    for ax in (heat, slope):
        style_axis(ax, grid="y")
        ax.axvspan(95, 110, color=ROSE_TINT, lw=0)
        ax.set_xlim(35, 110)
    heat.plot(100 * u, sweep.heat_mmbtu_per_h, color=FJORD_DEEP)
    heat.set_yticks([300, 400, 500])
    heat.set_ylabel("Heat (MMBtu/h)", fontsize=6.6)
    heat.set_title("Plant 10682", fontsize=7.3)
    heat.text(
        102.5,
        0.10,
        ">95% duct",
        transform=heat.get_xaxis_transform(),
        rotation=90,
        ha="center",
        va="bottom",
        fontsize=6.2,
        color=ROSE_DEEP,
    )
    heat.tick_params(axis="x", bottom=False, labelbottom=False)
    slope.plot(50 * (u[1:] + u[:-1]), np.diff(sweep.heat_mmbtu_per_h) / np.diff(100 * u), color=FJORD)
    slope.set_xlabel("Load (%)", fontsize=6.6)
    slope.set_xticks([40, 60, 80, 100])
    slope.set_ylabel("MMBtu/h per %", fontsize=6.2)

    actions = ["Hold", "Via 2+1", "Via 1+2", "Via 2+0", "Via 1+0", "Via 0+1", "Turndown to 1"]
    colors = [MIST, FJORD_DEEP, FJORD_ICE, FJORD, ROSE, ROSE_BLUSH, ROSE_DEEP]
    labels = [a.replace("Via ", "").replace("Turndown to 1", "1 GT online") for a in actions]
    phases = [
        ("2+2", "self_reserve", "deeper_feasible_hold", "Dual 2+2 · self-reserve"),
        ("2+1", "system_reserve", "below_hold_mol", "Dual 2+1 · deep trough"),
        ("2x1", "system_reserve", "deeper_feasible_hold", "Single 2×1"),
    ]
    first = None
    for i, (topology, reserve, profile, title) in enumerate(phases):
        ax = fig.add_axes([0.365 + 0.204 * i, 0.385, 0.18, 0.214], sharey=first)
        if i == 0:
            first = ax
        chosen = commitments[
            commitments.selected
            & commitments.topology.eq(topology)
            & commitments.reserve_boundary.eq(reserve)
            & commitments.demand_profile.eq(profile)
        ]
        matrix = chosen.pivot(index="policy", columns="duration_h", values="action").loc[POL_SEQ]
        codes = matrix.replace(r"^Hold.*", "Hold", regex=True).apply(lambda col: col.map(actions.index))
        ax.imshow(
            codes,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            cmap=ListedColormap(colors),
            vmin=-0.5,
            vmax=len(colors) - 0.5,
        )
        ax.set_title(title, fontsize=7.1)
        ticks = [2, 6, 10, 14]
        ax.set_xticks([matrix.columns.get_loc(hour) for hour in ticks], ticks, fontsize=6.1)
        ax.axhline(len(POL_SEQ) - 1.5, color=WHITE, lw=0.7)
        _label_regimes(ax, codes.to_numpy(), labels, colors)
        ax.set_xlabel("Duration (h)", fontsize=6.5)
        ax.set_yticks(range(8), ["0", "2.5k", "5k", "10k", "15k", "25k", "40k", r"Min $\mathrm{NO_x}$"], fontsize=6.2)
        ax.tick_params(labelleft=i == 0, left=i == 0, length=2)
        if i == 0:
            ax.set_ylabel("USD/short ton", fontsize=6.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    legend = [Patch(facecolor=c, label=name) for name, c in zip(labels, colors)]
    fig.legend(
        handles=legend,
        loc="center",
        bbox_to_anchor=(0.665, 0.320),
        ncol=7,
        frameon=False,
        handlelength=1.1,
        columnspacing=1.2,
        fontsize=6.5,
    )

    panel_header(fig, 0.03, 0.273, "c", "Priced dispatch crossover")
    ax = fig.add_axes([0.094, 0.063, 0.355, 0.164])
    style_axis(ax, grid="y")
    case = commitments[
        commitments.topology.eq("2+1")
        & commitments.duration_h.eq(7)
        & commitments.reserve_boundary.eq("self_reserve")
        & commitments.demand_profile.eq("deeper_feasible_hold")
        & commitments.model.eq("EquivGrey-Net")
        & commitments.shadow_price_usd_per_short_ton.notna()
        & np.isfinite(commitments.shadow_price_usd_per_short_ton)
    ].copy()
    case["obj_kusd"] = (
        shadow_price_objective(
            case.heat_mmbtu, case.afternoon_nox_lb, case.shadow_price_usd_per_short_ton
        )
        / 1000.0
    )
    piv = case.pivot(index="shadow_price_usd_per_short_ton", columns="action", values="obj_kusd").sort_index()
    prices_k = piv.index.to_numpy(dtype=float) / 1000.0
    rel = piv.subtract(piv["Hold 2+1"], axis=0)
    for mode, color, line, marker, lw in [
        ("Via 1+1", ROSE, "--", "o", 1.55),
        ("Via 2+0", FJORD_DEEP, "-", "s", 1.65),
        ("Via 0+2", SLATE, ":", "^", 1.15),
    ]:
        ax.plot(prices_k, rel[mode], color=color, ls=line, lw=lw, marker=marker, ms=2.8, label=mode)
    diff = (rel["Via 2+0"] - rel["Via 1+1"]).to_numpy()
    idx = int(np.where(np.diff(np.signbit(diff)))[0][0])
    switch = float(
        prices_k[idx]
        + (prices_k[idx + 1] - prices_k[idx]) * diff[idx] / (diff[idx] - diff[idx + 1])
    )
    ax.axvline(switch, ls=":", color=OCHRE_DEEP, lw=0.85)
    ax.text(
        switch + 1.0, 0.06, f"{switch:.1f}k", transform=ax.get_xaxis_transform(), color=OCHRE_DEEP, fontsize=7
    )
    ax.set_xlim(-0.8, 41.0)
    ax.set_xlabel(r"$\mathrm{NO_x}$ shadow price (thousand USD/short ton)", fontsize=7)
    ax.set_ylabel("Cost vs Hold 2+1 (thousand USD)", fontsize=6.7)
    ax.set_title("7 h self-reserve trough · dual 2+1 · lower = cheaper than hold", fontsize=6.6, pad=6)
    ax.legend(loc="upper left", frameon=False, fontsize=6.5, handlelength=1.8)

    panel_header(fig, 0.52, 0.273, "d", "Asymmetric block loading")
    upper = fig.add_axes([0.592, 0.155, 0.355, 0.078])
    lower = fig.add_axes([0.592, 0.063, 0.355, 0.072], sharex=upper)
    rows = surface[surface.topology.eq("2+1") & surface.reserve_boundary.eq("system_reserve")]
    series = []
    for demand, splits in rows.groupby("demand_mw"):
        splits = splits.sort_values("block_a_mw")
        objective = pd.Series(
            shadow_price_objective(splits.heat_mmbtu_per_h, splits.nox_lb_per_h, 5000.0),
            index=splits.index,
        )
        best = splits.loc[objective.idxmin()]
        reference = demand * 2 / 3
        # Leave out-of-range proportional splits as NaN.
        heat_ref = np.interp(reference, splits.block_a_mw, splits.heat_mmbtu_per_h, left=np.nan, right=np.nan)
        series.append((demand, best.block_a_mw - reference, heat_ref - best.heat_mmbtu_per_h))
    demand, deviation, saving = np.array(series).T
    for ax, y, color in [(upper, deviation, FJORD), (lower, saving, FJORD_DEEP)]:
        style_axis(ax, grid="y")
        ax.axhline(0, color=SLATE, lw=0.5, ls="--", alpha=0.7)
        ax.fill_between(demand, 0, y, color=tint(color, 0.13), lw=0)
        ax.plot(demand, y, color=color, lw=1.3)
    upper.tick_params(axis="x", bottom=False, labelbottom=False)
    upper.set_ylim(-32, 54)
    upper.set_yticks([-25, 0, 25, 50])
    upper.set_ylabel(r"$G_A^* − (2/3)D$ (MW)", fontsize=6.6)
    upper.text(
        0.98,
        0.96,
        "Plant 3 · 5,000 USD/short ton",
        transform=upper.transAxes,
        ha="right",
        va="top",
        fontsize=6.5,
        color=SLATE_DARK,
    )
    lower.set_ylim(-1.0, 19.0)
    lower.set_yticks([0, 8, 16])
    lower.set_ylabel("Heat saved\n(MMBtu/h)", fontsize=6.8)
    lower.set_xlabel("Facility output (MW)", fontsize=7)
    return save_figure(fig, fig_dir / "fig4_dualblock_multipath_crossover")


def _utility_comparisons(owners):
    """Pair rolling RMSEs by parent and order columns by 2025 CO2 improvement."""
    eligible = owners[owners.season_filter.eq("all") & owners.scope.eq("Complete trajectories")]
    errors = eligible.set_index(["year", "model_name", "parent_id"])
    ranking = errors.loc[2025, "equiv_grey_net", :]
    order = (
        (ranking.rolling_30_day_hour_rmse_co2_metric_ton / ranking.zero_shot_matched_hour_rmse_co2_metric_ton)
        .dropna()
        .sort_values()
        .index
    )
    labels, changes, badges = [], [], []
    for outcome, symbol in [("co2_metric_ton", r"$\mathrm{CO_2}$"), ("nox_lb", r"$\mathrm{NO_x}$")]:
        metric = "rolling_30_day_hour_rmse_" + outcome
        for comparison in ("Zero-shot", "ConfigGraph-Spline"):
            for year in (2025, 2026):
                net = errors.loc[year, "equiv_grey_net", :]
                if comparison == "Zero-shot":
                    reference = net["zero_shot_matched_hour_rmse_" + outcome]
                else:
                    reference = errors.loc[year, "config_graph_spline", :][metric]
                diff = (net[metric] - reference).dropna()
                if (
                    not diff.index.sort_values().equals(order.sort_values())
                    or (reference.loc[order] <= 0).any()
                ):
                    raise ValueError("Utility heatmap requires identical pairs and positive reference errors")
                p = wilcoxon(diff, method="exact").pvalue
                if p < 1e-4:
                    significance = r"$p<10^{-5}$" if p < 1e-5 else r"$p<10^{-4}$"
                else:
                    significance = r"$p<0.001$" if p < 0.001 else f"$p={p:.3f}$"
                badges.append(f"{(diff < 0).sum()}/{len(diff)}  ·  {significance}")
                changes.append(100 * diff.loc[order] / reference.loc[order])
                labels.append(f"{year} · {comparison} · {symbol}")
    return np.array(changes), labels, badges


def fig5(data_dir: Path, fig_dir: Path) -> list[Path]:
    """Compare forecast errors and decision regret across operators."""
    forecasts = matched_forecasts(load_table(data_dir, "fig5_prospective_benchmark"))
    decisions = matched_forecasts(load_table(data_dir, "fig5_decision_regret"))
    donor = load_table(data_dir, "fig5_donor_support_shrinkage")
    owners = load_table(data_dir, "fig5_parent_level_adaptation_32")
    models = ["iso_msg_uc", "catboost", "config_graph_spline", "equiv_grey_net"]
    names = ["ISO MSG-UC", "CatBoost", "ConfigGraph-Spline", "EquivGrey-Net"]
    fig = create_figure(width=8.2, height=8.74)

    panel_header(fig, 0.03, 0.974, "a", "Forecast errors at unseen utilities")
    ax_a1 = fig.add_axes([0.156, 0.751, 0.373, 0.16])
    ax_a2 = fig.add_axes([0.585, 0.751, 0.373, 0.16])
    sample = forecasts[forecasts.season_filter.eq("all") & forecasts.scope.eq("Complete trajectories")]
    errors = sample.set_index(["cohort", "adaptation_mode", "model_name"]).sort_index()
    positions = np.arange(len(models))
    modes = [
        ("zero_shot", -0.22, tint(SLATE, 0.35), SLATE, "2025 zero-shot"),
        ("january_30_day", 0.00, FJORD_ICE, FJORD_MID, "2025 Jan. 30-d"),
        ("rolling_30_day", 0.22, FJORD, FJORD_DEEP, "2025 rolling"),
    ]
    for axis, outcome in [(ax_a1, "hour_rmse_co2_metric_ton"), (ax_a2, "hour_rmse_nox_lb")]:
        style_axis(axis, grid="x")
        for mode, offset, fill, edge, label in modes:
            values = errors.loc["2025 unseen", mode, :][outcome].reindex(models)
            bars = axis.barh(
                positions + offset, values, height=0.215, facecolor=fill, edgecolor=edge, lw=0.5, label=label
            )
            if mode == "rolling_30_day":
                # Center the visible numerals within each narrow bar, allowing for serif descenders.
                for text in axis.bar_label(
                    bars, fmt="%.2f", label_type="center", color=WHITE, fontsize=5.6, weight="bold"
                ):
                    text.set_position((0, -0.8))
                next_year = errors.loc["2026Q1–Q3 unseen", mode, :][outcome].reindex(models)
                axis.scatter(
                    next_year,
                    positions + offset,
                    s=13,
                    marker="D",
                    facecolor=OCHRE,
                    edgecolor=CHARCOAL,
                    lw=0.5,
                    zorder=6,
                    label="2026 rolling",
                )
    ax_a1.set_yticks(positions, names, fontsize=6.4, fontweight="bold")
    ax_a2.set_yticks([])
    ax_a1.set_xlim(0, 19.0)
    ax_a2.set_xlim(0, 142.0)
    ax_a1.set_xlabel(r"Unseen hourly $\mathrm{CO_2}$ RMSE (t/h)", fontsize=6.6)
    ax_a2.set_xlabel(r"Unseen hourly $\mathrm{NO_x}$ RMSE (lb/h)", fontsize=6.6)
    handles, labels = ax_a1.get_legend_handles_labels()
    order = [labels.index(mode[-1]) for mode in modes] + [labels.index("2026 rolling")]
    ax_a1.legend(
        handles=[handles[i] for i in order],
        frameon=False,
        fontsize=6.4,
        loc="lower center",
        bbox_to_anchor=(1.04, 1.02),
        ncol=4,
        columnspacing=0.8,
    )

    panel_header(fig, 0.03, 0.690, "b", "Error change by utility")
    ax_b = fig.add_axes([0.203, 0.523, 0.640, 0.120])
    changes, labels, badges = _utility_comparisons(owners)
    image = ax_b.imshow(
        changes, aspect="auto", cmap=CMAP_FJORD_ROSE, vmin=-65, vmax=65, interpolation="nearest"
    )
    for col in range(1, changes.shape[1]):
        ax_b.axvline(col - 0.5, color=WHITE, lw=0.55)
    for row in range(1, len(labels)):
        ax_b.axhline(row - 0.5, color=CHARCOAL if row == 4 else WHITE, lw=0.95 if row == 4 else 0.55)
    for row, badge in enumerate(badges):
        ax_b.text(
            1.018,
            row,
            badge,
            transform=ax_b.get_yaxis_transform(),
            va="center",
            fontsize=6.2,
            weight="bold",
            color=FJORD_DEEP,
        )
    ax_b.text(1.018, 1.065, "Wins · Wilcoxon $p$", transform=ax_b.transAxes, fontsize=6.4, color=SLATE_DARK)
    ax_b.text(
        -0.012,
        1.065,
        "EquivGrey-Net rolling vs",
        ha="right",
        transform=ax_b.transAxes,
        fontsize=6.5,
        weight="bold",
        color=SLATE_DARK,
    )
    ax_b.set_yticks(range(len(labels)), labels, fontsize=6.2)
    ax_b.set_xticks(range(changes.shape[1]), [f"U{i + 1}" for i in range(changes.shape[1])], fontsize=5.9)
    ax_b.set_xlabel("Held-out utility", fontsize=6.5)
    for spine in ax_b.spines.values():
        spine.set_color(SLATE)
        spine.set_linewidth(0.55)
    scale = fig.add_axes([0.203 + (0.640 - 0.218) / 2, 0.666, 0.218, 0.007])
    colorbar = fig.colorbar(image, cax=scale, orientation="horizontal", extend="both")
    colorbar.outline.set_linewidth(0.4)
    colorbar.ax.tick_params(labelsize=5.5, length=1.8, pad=1)
    scale.set_title("RMSE change (%, blue = better)", fontsize=6.2, pad=2, color=SLATE)

    panel_header(fig, 0.03, 0.465, "c", "Cross-oracle dispatch regret")
    ax_c = fig.add_axes([0.234, 0.295, 0.702, 0.112])
    optimizers = [
        "EquivGrey-Net Epigraph MILP",
        "ConfigGraph-Spline",
        "ISO MSG-UC",
        "Matched-Menu CatBoost",
        "Proportional CatBoost",
    ]
    oracles = ["EquivGrey-Net", "ConfigGraph-Spline", "ISO MSG-UC", "CatBoost"]
    replay = replay_table(data_dir)
    matrix = (
        replay[replay.policy.eq("$5,000/ton")]
        .pivot(index="optimizer", columns="scoring_model", values="mean_regret")
        .loc[optimizers, oracles]
    )
    im = ax_c.imshow(matrix, cmap=CMAP_ROSE, vmin=0, aspect="auto", interpolation="nearest")
    ax_c.set_xticks(range(4), oracles, fontsize=7)
    ax_c.set_yticks(
        range(5),
        [
            "EquivGrey-Net",
            "ConfigGraph-Spline",
            "ISO MSG-UC",
            "CatBoost (matched menu)",
            "CatBoost (proportional)",
        ],
        fontsize=6.9,
    )
    ax_c.set_title("Evaluation oracle", fontsize=7.4, weight="bold", pad=6)
    ax_c.set_ylabel("Dispatch optimizer", fontsize=7.4, weight="bold", labelpad=8)
    ax_c.xaxis.tick_top()
    ax_c.tick_params(length=0, pad=4)
    for (row, col), amount in np.ndenumerate(matrix.to_numpy()):
        face = SURFACE if np.isclose(amount, 0) else "none"
        ax_c.add_patch(
            Rectangle(
                (col - 0.5, row - 0.5), 1, 1, facecolor=face, edgecolor=MIST, lw=0.55, clip_on=False
            )
        )
        ink = WHITE if im.norm(amount) > 0.64 else CHARCOAL
        ax_c.text(col, row, "$" + f"{amount:,.0f}", ha="center", va="center", fontsize=7.4, color=ink)
    for spine in ax_c.spines.values():
        spine.set_visible(False)
    ax_c.set_xlabel(
        r"Mean regret (\$/window) at \$5,000/short ton · 2,537 strict self-reserve windows", fontsize=7.1
    )

    panel_header(fig, 0.03, 0.244, "d", "Decision regret and donor support")
    ax_d1 = fig.add_axes([0.15, 0.055, 0.445, 0.146])
    ax_d2 = fig.add_axes([0.662, 0.055, 0.285, 0.146])
    style_axis(ax_d1, grid="x")
    style_axis(ax_d2, grid="y")

    yd = np.arange(len(models))
    shutdown = decisions[decisions.season_filter.eq("all") & decisions.scope.eq("Shutdown minus keep")]
    loss = "parent_weighted_regret_nox_lb"
    seen = shutdown[shutdown.adaptation_mode.eq("frozen") & shutdown.cohort.str.endswith(" seen")]
    weighted = (seen[loss] * seen.tasks).groupby(seen.model_name).sum()
    v_seen = (weighted / seen.groupby("model_name").tasks.sum()).loc[models].to_numpy()
    rolling = (
        shutdown[shutdown.adaptation_mode.eq("rolling_30_day")]
        .pivot(index="model_name", columns="cohort", values=loss)
        .loc[models]
    )
    v_u25 = rolling["2025 unseen"].to_numpy()
    v_u26 = rolling["2026Q1–Q3 unseen"].to_numpy()

    ax_d1.barh(
        yd - 0.25,
        v_seen,
        height=0.20,
        facecolor=tint(SLATE, 0.36),
        edgecolor=SLATE_DARK,
        lw=0.45,
        label="Seen (62)",
    )
    ax_d1.barh(
        yd + 0.00,
        v_u25,
        height=0.20,
        facecolor=FJORD_ICE,
        edgecolor=FJORD_MID,
        lw=0.45,
        label="2025 unseen (9)",
    )
    ax_d1.barh(
        yd + 0.25, v_u26, height=0.20, facecolor=FJORD, edgecolor=FJORD_DEEP, lw=0.45, label="2026 unseen (6)"
    )
    for container in ax_d1.containers:
        for lbl in ax_d1.bar_label(container, fmt="%.2f", padding=3.0, fontsize=5.7, color=CHARCOAL):
            lbl.set_path_effects([pe.withStroke(linewidth=1.5, foreground=WHITE)])
    ax_d1.set_yticks(yd, names, fontsize=6.4, fontweight="bold")
    ax_d1.set_ylim(-0.55, len(models) - 0.45)
    ax_d1.set_xlim(0, max(max(v_seen), max(v_u25), max(v_u26)) * 1.26)
    ax_d1.set_xlabel(r"$\mathrm{NO_x}$ regret (lb)", fontsize=6.4)
    ax_d1.legend(
        frameon=False,
        fontsize=5.9,
        loc="lower center",
        bbox_to_anchor=(0.50, 1.02),
        ncol=3,
        columnspacing=1.1,
        handlelength=0.9,
        handletextpad=0.45,
    )

    bin_labels = ["0", "1", "2", "3–5", "6+"]
    bins = pd.cut(donor.n_donor_parents, bins=[-1, 0, 1, 2, 5, np.inf], labels=bin_labels)
    bin_positions = np.arange(len(bin_labels))
    medians = 100 * donor.dependent_hardware_weight.groupby(bins, observed=False).median()
    bar_cols_d = [FJORD_TINT, FJORD_ICE, FJORD_MID, FJORD, FJORD_DEEP]
    ax_d2.bar(bin_positions, medians, width=0.56, color=bar_cols_d, edgecolor=CHARCOAL, lw=0.55)
    for xi, wv in zip(bin_positions, medians):
        ax_d2.text(
            xi,
            wv + 1.1,
            f"{wv:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.2,
            weight="bold",
            color=FJORD_DEEP,
        )
    ax_d2.set_xticks(bin_positions, bin_labels, fontsize=6.0)
    ax_d2.set_ylim(0, max(max(medians) * 1.28, 35.0))
    ax_d2.set_xlabel("Donor parents $m$", fontsize=6.4)
    ax_d2.set_ylabel(r"Median prior cap $w_{\mathrm{hw}}$ (%)", fontsize=6.4)
    ax_d2.text(
        0.05, 0.88, r"$w_{\mathrm{hw}} = m/(m+24)$", transform=ax_d2.transAxes, color=SLATE_DARK, fontsize=7
    )

    return save_figure(fig, fig_dir / "fig5_prospective_benchmark_and_regret")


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
    frontiers = load_table(data_dir, "fig6_same_service_pareto_milp")
    pmap = load_table(
        data_dir,
        "fig6_pretrough_policy_map",
        columns=["window", "regime_slice", "stratum", "boundary", "policy", "action_family"],
    )
    wear = load_table(data_dir, "fig6_wear_tipping_2d_gt_st")
    owner_data = load_table(data_dir, "fig6_tmle_bootstrap_and_parents")

    fig = create_figure(width=8.2, height=9.0)

    panel_header(fig, 0.03, 0.975, "a", "Stack and grid emissions")
    ax_a1 = fig.add_axes([0.106, 0.710, 0.345, 0.207])
    ax_a2 = fig.add_axes([0.600, 0.710, 0.345, 0.207])
    style_axis(ax_a1, grid="y")
    style_axis(ax_a2, grid="both")

    fleet = frontiers[frontiers.regime_slice.eq("full_market_fleet") & frontiers.period.eq("all_2025_2026q3")]
    marginal = (
        fleet[
            fleet.boundary.eq("ba_cems_marginal") & fleet.stratum.eq("all") & fleet.topology_group.eq("all")
        ]
        .set_index("policy")
        .loc[POL_SEQ]
    )
    emissions = marginal[[STACK, GRID, NET]]
    changes = (emissions.iloc[1:] - emissions.loc["Fuel-Min"]) / 1000
    xp = np.arange(len(changes))
    stack_change, grid_change, net_change = changes.to_numpy().T

    ax_a1.axvspan(2.5, 5.5, facecolor=OCHRE_TINT, alpha=0.90, zorder=0)
    ax_a1.axhline(0.0, color=CHARCOAL, lw=0.65, ls=":", zorder=2)
    ax_a1.bar(
        xp - 0.15,
        stack_change,
        width=0.28,
        facecolor=ROSE,
        edgecolor=CHARCOAL,
        lw=0.5,
        zorder=3,
        label=f"Stack ({stack_change[-1]:+.0f}k)".replace("-", "−"),
    )
    ax_a1.bar(
        xp + 0.15,
        grid_change,
        width=0.28,
        facecolor=OCHRE,
        edgecolor=CHARCOAL,
        lw=0.5,
        zorder=3,
        label=f"BA grid ({grid_change[-1]:+.0f}k)".replace("-", "−"),
    )
    ax_a1.plot(xp, net_change, color=FJORD_DEEP, lw=1.65, zorder=4)
    ax_a1.scatter(
        xp,
        net_change,
        s=20,
        marker="D",
        facecolor=CHARCOAL,
        edgecolor=WHITE,
        lw=0.45,
        zorder=5,
        label="Net",
    )
    ax_a1.annotate(
        f"Min: {net_change[-1]:.0f}k".replace("-", "−"),
        (xp[-1], net_change[-1]),
        xytext=(-12, -2),
        textcoords="offset points",
        ha="right",
        va="center",
        arrowprops=dict(arrowstyle="-", color=FJORD_DEEP, lw=0.7, shrinkB=4),
        fontsize=6.7,
        color=FJORD_DEEP,
        weight="bold",
    )
    co2_delta = marginal.co2_ton - marginal.co2_ton.at["Fuel-Min"]
    nox_share_40k = 100.0 * net_change[5] / net_change[-1]
    co2_share_40k = 100.0 * co2_delta.at["$40,000/ton"] / co2_delta.at["min_afternoon_nox"]
    ax_a1.annotate(
        rf"\$40k: {nox_share_40k:.1f}% of Min" + "\n" + rf"({co2_share_40k:.2f}% $\Delta\mathrm{{CO_2}}$)",
        (xp[5], net_change[5]),
        xytext=(-14, -34),
        textcoords="offset points",
        ha="right",
        va="top",
        arrowprops=dict(arrowstyle="->", color=OCHRE_DEEP, lw=0.7, shrinkB=4),
        fontsize=5.95,
        color=OCHRE_DEEP,
        weight="bold",
    )
    ax_a1.set_ylim(min(float(net_change.min()) * 1.13, -495.0), 42.0)
    ax_a1.text(
        4.0, 34.0, r"\$15k–\$40k", ha="center", va="top", fontsize=6.1, fontweight="bold", color=OCHRE_DEEP
    )
    ax_a1.set_xticks(xp, ["2.5k", "5k", "10k", "15k", "25k", "40k", "Min"], fontsize=6.3)
    ax_a1.set_xlabel("Shadow price (USD/short ton)", fontsize=6.5)
    ax_a1.set_ylabel(r"Fleet $\Delta\mathrm{NO_x}$ vs Fuel ($10^3$ lb)", fontsize=6.5)
    ax_a1.legend(
        frameon=True, facecolor=WHITE, framealpha=0.92, edgecolor="none", fontsize=6.0, loc="lower left"
    )

    warm = fleet[fleet.stratum.eq(WARM)]
    nonattainment = warm[warm.topology_group.eq("all")]
    ax_a2.axhline(0.0, color=CHARCOAL, lw=0.65, ls=":")
    ax_a2.axvline(0.0, color=CHARCOAL, lw=0.65, ls=":")

    for boundary, color, line, marker, label in [
        ("high_solar_curtailment", FJORD_MID, ":", "o", "Solar curt."),
        ("ba_cems_marginal", FJORD_DEEP, "-", "D", "BA marginal"),
        ("ba_peaker_non_ccgt", ROSE, "--", "s", "Peaker bnd."),
    ]:
        frontier = nonattainment[nonattainment.boundary.eq(boundary)].set_index("policy").loc[POL_SEQ]
        carbon = (frontier.co2_ton - frontier.co2_ton.at["Fuel-Min"]) / 1000
        mass = frontier.net_system_afternoon_nox_lb
        nox = (mass - mass.at["Fuel-Min"]) / 1000
        ax_a2.plot(carbon, nox, color=color, ls=line, lw=1.55, label=label, zorder=4)
        if boundary != "ba_cems_marginal":
            ax_a2.scatter(
                carbon.iloc[-1],
                nox.iloc[-1],
                marker=marker,
                s=22,
                color=color,
                edgecolor=WHITE,
                lw=0.5,
                zorder=5,
            )
            continue
        for policy, caption, offset in [
            ("$15,000/ton", "$15k", (8, 3)),
            ("$40,000/ton", "$40k", (15, -1)),
            ("min_afternoon_nox", "Min", (7, 3)),
        ]:
            point = carbon.at[policy], nox.at[policy]
            ax_a2.scatter(*point, marker=marker, s=20, facecolor=OCHRE, edgecolor=CHARCOAL, lw=0.5, zorder=5)
            ax_a2.annotate(
                caption,
                point,
                xytext=offset,
                textcoords="offset points",
                fontsize=6.4,
                weight="bold",
                color=OCHRE_DEEP,
                zorder=6,
            )
        knee = "$40,000/ton"
        ax_a2.annotate(
            r"\$15k–\$40k Pareto knee",
            (carbon.at[knee], nox.at[knee]),
            xytext=(120, -31),
            color=OCHRE_DEEP,
            fontsize=6.6,
            va="center",
            arrowprops=dict(arrowstyle="->", color=OCHRE_DEEP, lw=0.75, shrinkB=4),
            zorder=6,
        )

    ax_a2.set_xlabel(r"$\Delta\mathrm{CO_2}$ ($10^3$ t)", fontsize=6.5)
    ax_a2.set_ylabel(r"Nonattain. $\Delta\mathrm{NO_x}$ ($10^3$ lb)", fontsize=6.5)
    ax_a2.legend(
        frameon=True, facecolor=WHITE, framealpha=0.90, edgecolor="none", fontsize=6.0, loc="lower left"
    )

    panel_header(fig, 0.030, 0.637, "b", "Commitment and internal flexibility")
    ax_b = fig.add_axes([0.092, 0.380, 0.537, 0.200])
    ax_b_in = fig.add_axes([0.760, 0.385, 0.175, 0.185])
    ax_b.set_xlim(-0.14, 1.14)
    ax_b.set_ylim(0, 1.05)
    ax_b.set_axis_off()
    style_axis(ax_b_in, grid="y")

    actions = pmap[
        (pmap["regime_slice"] == "full_market_fleet")
        & (pmap["stratum"] == WARM)
        & (pmap["boundary"] == "ba_cems_marginal")
        & pmap["policy"].isin(["Fuel-Min", "$15,000/ton", "min_afternoon_nox"])
    ].copy()
    actions["family"] = actions.action_family.map(_map_action_family)
    schedules = actions.pivot(index="window", columns="policy", values="family")
    if (
        schedules.isna().any().any()
        or len(schedules)
        != nonattainment.loc[
            nonattainment.boundary.eq("ba_cems_marginal") & nonattainment.policy.eq("Fuel-Min"), "windows"
        ].item()
    ):
        raise ValueError("Alluvial flows must cover the same windows at all three policies")

    families = ["Hold", "Consolidate", "Warm 1+1", "Turndown", "Shutdown"]
    colors = {
        "Hold": SLATE,
        "Consolidate": FJORD_DEEP,
        "Warm 1+1": OCHRE,
        "Turndown": FJORD_MID,
        "Shutdown": ROSE_DEEP,
    }
    gap = 0.066
    height_per_window = (1.0 - gap * (len(families) - 1)) / len(schedules)

    stages = [
        ("Fuel-Min", 0.0, "Fuel"),
        ("$15,000/ton", 0.49, "$15k/short ton"),
        ("min_afternoon_nox", 0.98, r"Min-$\mathrm{NO_x}$"),
    ]
    node_width = 0.021
    tops = {}
    for policy, x, title in stages:
        counts = schedules[policy].value_counts().reindex(families, fill_value=0)
        top = 1.0
        tops[policy] = {}
        for family, count in counts.items():
            height = count * height_per_window
            tops[policy][family] = top
            center = top - height / 2
            color = colors[family]
            ax_b.add_patch(
                Rectangle((x, top - height), node_width, height, facecolor=color, edgecolor="none", zorder=4)
            )
            if policy == "$15,000/ton":
                offset = {"Consolidate": 0.014, "Warm 1+1": -0.014}.get(family, 0)
                if offset:
                    ax_b.plot(
                        [x - 0.043, x - 0.022, x], [center + offset, center + offset, center],
                        color=color, lw=0.6, zorder=5,
                    )
                ax_b.text(
                    x - (0.053 if offset else 0.021),
                    center + offset,
                    f"{family}  {count:,}",
                    ha="right",
                    color=OCHRE_DEEP if family == "Warm 1+1" else color,
                    weight="bold",
                    va="center",
                    fontsize=6.25,
                    zorder=5,
                    path_effects=[pe.withStroke(linewidth=1.9, foreground=WHITE)],
                )
            else:
                left = policy == "Fuel-Min"
                ax_b.text(
                    x - 0.021 if left else x + node_width + 0.021,
                    center,
                    f"{count:,}",
                    ha="right" if left else "left",
                    va="center",
                    fontsize=6.4,
                )
            top -= height + gap
        ax_b.text(
            x + node_width / 2,
            1.038,
            title,
            ha="center",
            va="bottom",
            fontsize=6.8,
            weight="bold",
            color=FJORD_DEEP,
        )

    for (source, x0, _), (target, x1, _) in zip(stages, stages[1:]):
        flows = schedules.groupby([source, target]).size()
        outgoing, incoming = tops[source].copy(), tops[target].copy()
        for start in families:
            for end in families:
                count = flows.get((start, end), 0)
                if not count:
                    continue
                height = count * height_per_window
                draw_alluvial_ribbon(
                    ax_b,
                    x0 + node_width,
                    outgoing[start] - height,
                    outgoing[start],
                    x1,
                    incoming[end] - height,
                    incoming[end],
                    color=colors[end],
                    alpha=0.44 if start != end else 0.18,
                )
                outgoing[start] -= height
                incoming[end] -= height

    parity = warm[warm.boundary.eq("same_plant_internal") & warm.policy.eq("min_afternoon_nox")]
    internal = parity.set_index("topology_group").loc[["dual_block", "single_block"]]
    shares = 100 * internal.changed_windows / internal.windows
    labels = []
    ax_b_in.bar([0, 1], shares, width=0.56, color=[FJORD, ROSE_MID], edgecolor=CHARCOAL, lw=0.5)
    for i, (name, color) in enumerate([("Dual", FJORD_DEEP), ("Single", ROSE_DEEP)]):
        counts = internal.iloc[i]
        labels.append(f"{name}\n({counts.changed_windows}/{counts.windows})")
        ax_b_in.text(
            i,
            shares.iloc[i] + 2.5,
            f"{shares.iloc[i]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.3,
            weight="bold",
            color=color,
        )
    ax_b_in.set_xticks([0, 1], labels, fontsize=6.2)
    ax_b_in.set_ylim(0, max(shares.max() * 1.25, 95.0))
    ax_b_in.set_ylabel("Internal shift (%)", fontsize=6.4)
    feasibility = internal.windows / internal.eligible_windows
    ratio = feasibility.at["dual_block"] / feasibility.at["single_block"]
    shift = shares.at["dual_block"] / shares.at["single_block"]
    us_parity = (
        fleet[
            fleet.stratum.eq("all")
            & fleet.boundary.eq("same_plant_internal")
            & fleet.policy.eq("min_afternoon_nox")
        ]
        .set_index("topology_group")
        .loc[["dual_block", "single_block"]]
    )
    us_feas = us_parity.windows / us_parity.eligible_windows
    us_ratio = us_feas.at["dual_block"] / us_feas.at["single_block"]
    ax_b_in.set_title(r"Summer nonattain. (Min-$\mathbf{NO_x}$)", fontsize=6.3, weight="bold", pad=16)
    ax_b_in.text(
        0.5,
        1.03,
        f"{ratio:.1f}× ≥2 paths ({us_ratio:.1f}× US) · {shift:.2f}× shift",
        transform=ax_b_in.transAxes,
        fontsize=5.85,
        va="bottom",
        ha="center",
        weight="bold",
        color=FJORD_DEEP,
    )

    panel_header(fig, 0.03, 0.319, "c", "Sensitivity to turbine start costs")
    ax_c = fig.add_axes([0.093, 0.067, 0.290, 0.201])
    style_axis(ax_c, grid="none")

    dual_wear = (
        wear[
            (wear["regime_slice"] == "full_market_fleet")
            & (wear["topology_group"] == "dual_block")
            & np.isclose(wear["gas_usd_per_mmbtu"], 4.5)
            & (wear["gt_wear_usd"] <= 15000)
        ]
        .groupby(["gt_wear_usd", "st_wear_usd"], as_index=False)[["windows", "active_windows"]]
        .sum()
    )
    dual_wear["pct"] = 100.0 * dual_wear["active_windows"] / np.maximum(dual_wear["windows"], 1)
    wear_grid = dual_wear.pivot(index="st_wear_usd", columns="gt_wear_usd", values="pct").sort_index()
    gt_cost = wear_grid.columns.to_numpy(dtype=float) / 1000.0
    st_cost = wear_grid.index.to_numpy(dtype=float) / 1000.0
    active_share = wear_grid.to_numpy(dtype=float)

    levels = [10, 12, 15, 18, 20]
    field = ax_c.contourf(gt_cost, st_cost, active_share, levels=np.linspace(6, 21, 61), cmap=CMAP_FJORD)
    contours = ax_c.contour(gt_cost, st_cost, active_share, levels=levels, colors=CHARCOAL, linewidths=0.65)
    anchors = [(10, 6), (6, 9), (5, 18), (1.7, 33)]
    for text in ax_c.clabel(
        contours, levels=[10, 12, 15, 18], fmt="%.0f%%", fontsize=6.0, inline=True, inline_spacing=2.5, manual=anchors
    ):
        text.set_rotation(0)
        lbl_txt = text.get_text()
        if lbl_txt in ("15%", "18%"):
            text.set_color(WHITE)
            text.set_fontweight("bold")
            text.set_path_effects([pe.withStroke(linewidth=1.3, foreground=FJORD_DEEP)])
        else:
            text.set_color(CHARCOAL)
            text.set_path_effects([pe.withStroke(linewidth=1.4, foreground=FJORD_TINT)])
    ax_c.text(
        0.48,
        45.5,
        "20%",
        ha="left",
        va="center",
        fontsize=6.0,
        fontweight="bold",
        color=WHITE,
        path_effects=[pe.withStroke(linewidth=1.3, foreground=FJORD_DEEP)],
    )
    ax_c.scatter(0, 0, s=27, marker="D", color=OCHRE, edgecolor=CHARCOAL, lw=0.6, zorder=6, clip_on=False)
    ax_c.annotate(
        f"Baseline {wear_grid.loc[0, 0]:.1f}%",
        (0, 0),
        xytext=(34, 2),
        textcoords="offset points",
        color=OCHRE_DEEP,
        weight="bold",
        fontsize=6.3,
        path_effects=[pe.withStroke(linewidth=1.8, foreground=WHITE)],
    )
    cb_w = fig.colorbar(field, ax=ax_c, ticks=levels, pad=0.025, fraction=0.048)
    cb_w.outline.set_linewidth(0.45)
    cb_w.ax.tick_params(labelsize=5.6)
    cb_w.set_label("Wear-active dual windows (%)", fontsize=6.0)
    ax_c.set_xlabel(r"GT start-wear cost ($\mathrm{USD\,10^3}$/GT start)", fontsize=6.5)
    ax_c.set_ylabel(r"ST start-wear cost ($\mathrm{USD\,10^3}$/ST start)", fontsize=6.5)

    panel_header(fig, 0.466, 0.319, "d", "Owner-level abatement gains")
    ax_d = fig.add_axes([0.602, 0.067, 0.265, 0.201])
    style_axis(ax_d, grid="x")
    ax_d.set_xscale("symlog", linthresh=100.0, linscale=1.0)

    owners = owner_data[owner_data["aux_scaling"] == "net_gross_aligned"].copy()
    owners["gain_lb"] = -owners["delta_reported_net"].astype(float)

    lanes = [
        ("nonattainment", "min_afternoon_nox", "single", 0.0, ROSE_MID, "Nonattain. Single\n(29 strata)"),
        ("nonattainment", "min_afternoon_nox", "dual", 0.85, FJORD_MID, "Nonattain. Dual\n(4 strata)"),
        ("full_fleet", "$5,000/ton", "single", 2.05, ROSE, "Fleet Single ($5k)\n(60 owners)"),
        ("full_fleet", "$5,000/ton", "dual", 2.90, FJORD, "Fleet Dual ($5k)\n(13 owners)"),
        ("full_fleet", "min_afternoon_nox", "single", 4.10, ROSE_DEEP, "Fleet Single (MinN)\n(60 owners)"),
        ("full_fleet", "min_afternoon_nox", "dual", 4.95, FJORD_DEEP, "Fleet Dual (MinN)\n(13 owners)"),
    ]
    ax_d.axvline(0.0, color=CHARCOAL, lw=0.90, ls="--", zorder=2)
    key = []
    for topology, color, face in [("Dual", FJORD, OCHRE), ("Single", ROSE, WHITE)]:
        key.append(Line2D([], [], ls="", marker="o", color=color, ms=4, label=f"{topology} owner"))
        key.append(
            Line2D(
                [], [], marker="D", color=CHARCOAL, mfc=face, lw=1, ms=4, label=f"{topology} mean and 95% CI"
            )
        )
    ax_d.legend(
        handles=key,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.025),
        ncol=2,
        frameon=False,
        fontsize=6.0,
        handlelength=1.3,
        columnspacing=1.4,
    )
    rng = np.random.default_rng(202608)

    all_gains = []
    for scope, policy, topology, y_row, color, _ in lanes:
        parents = owners[
            (owners["scope"] == scope)
            & (owners["policy"] == policy)
            & (owners["row_type"] == "parent_summary")
            & (owners["topology"] == topology)
        ]
        if parents.empty:
            continue
        gains = parents["gain_lb"].to_numpy()
        all_gains.extend(gains.tolist())
        sz = np.clip(6.0 + 0.20 * np.sqrt(parents["n_entries"].to_numpy()), 7.0, 26.0)
        yj = (
            y_row + rng.uniform(-0.24, 0.24, size=len(gains))
            if len(gains) > 5
            else np.linspace(y_row - 0.10, y_row + 0.10, len(gains))
        )
        ax_d.scatter(
            gains,
            yj,
            s=sz,
            facecolor=color,
            edgecolor="none",
            alpha=0.48 if topology == "single" else 0.74,
            zorder=4,
        )

        weighted = (
            ("precision_weight" in parents.columns)
            and parents["precision_weight"].notna().all()
            and bool((parents["precision_weight"] > 0).any())
        )
        if weighted:
            mean_gain, var_gain = weighted_arm_moments(gains, parents["precision_weight"].to_numpy(dtype=float))
            standard_error = float(np.sqrt(var_gain))
        else:
            mean_gain = float(gains.mean())
            standard_error = float(gains.std(ddof=1) / np.sqrt(max(len(gains), 1))) if len(gains) > 1 else 0.0
        lower, upper = mean_gain - 1.96 * standard_error, mean_gain + 1.96 * standard_error
        ax_d.plot([lower, upper], [y_row, y_row], color=CHARCOAL, lw=1.25, zorder=5)
        ax_d.plot([lower, lower], [y_row - 0.10, y_row + 0.10], color=CHARCOAL, lw=0.95, zorder=5)
        ax_d.plot([upper, upper], [y_row - 0.10, y_row + 0.10], color=CHARCOAL, lw=0.95, zorder=5)
        ax_d.scatter(
            [mean_gain],
            [y_row],
            s=36,
            marker="D",
            facecolor=OCHRE if topology == "dual" else WHITE,
            edgecolor=CHARCOAL,
            lw=0.85,
            zorder=6,
        )

    for single, dual in zip(lanes[::2], lanes[1::2]):
        scope, policy, _, low, *_ = single
        high = dual[3]
        mid = (low + high) / 2
        exact = scope == "nonattainment"
        summary = "randomization_summary" if exact else "precision_randomization_summary"
        row = owners[owners.scope.eq(scope) & owners.policy.eq(policy) & owners.row_type.eq(summary)].iloc[0]
        delta = row.contrast_dual_minus_single
        if exact:
            p = row.reported_p_exact
            tag = rf"$\Delta={delta:+.1f}$ lb" + "\n" + rf"$p_{{\mathrm{{exact}}}}={p:.3f}$"
        else:
            p = row.reported_p_studentized
            tag = rf"$\Delta_w={delta:+.1f}$ lb" + "\n" + rf"$p_{{\mathrm{{stud}}}}={p:.3f}$"
        transform = ax_d.get_yaxis_transform()
        ax_d.plot(
            [1.01, 1.04, 1.04, 1.01],
            [low, low, high, high],
            transform=transform,
            color=MIST,
            lw=0.8,
            clip_on=False,
        )
        ax_d.plot([1.04, 1.065], [mid, mid], transform=transform, color=MIST, lw=0.8, clip_on=False)
        ax_d.text(
            1.085,
            mid,
            tag,
            transform=transform,
            va="center",
            fontsize=6.4,
            weight="bold" if p < 0.05 else "normal",
            color=FJORD_DEEP if p < 0.05 else SLATE_DARK,
        )

    xmin_d = min(min(all_gains) * 1.15, -700.0) if all_gains else -700.0
    xmax_d = max(max(all_gains) * 1.25, 1100.0) if all_gains else 1100.0
    ax_d.set_yticks([lane[3] for lane in lanes], [lane[5] for lane in lanes], fontsize=5.7)
    ax_d.set_xlim(xmin_d, xmax_d)
    ax_d.set_xticks([-600, -100, 0, 100, 600], ["−600", "−100", "0", "100", "600"], fontsize=6.1)
    ax_d.set_xticks([-10, 10], minor=True)
    ax_d.tick_params(axis="x", which="minor", labelbottom=False, length=1.7, width=0.45, color=SLATE)
    ax_d.set_ylim(-0.45, 5.45)
    ax_d.set_xlabel(r"Net $\mathrm{NO_x}$ abatement gain" + "\n(Reported − Policy, lb/entry)", fontsize=6.4)

    return save_figure(fig, fig_dir / "fig6_pretrough_pareto_and_wear_frontier")
