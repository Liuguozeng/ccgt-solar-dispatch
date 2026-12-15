"""Calculate the manuscript and supplementary table summaries from the study data."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .io import load_table
from .dispatch import evaluate_zero_import_parity
from .tmle_inference import kish_weights

MODEL = "equiv_grey_net"
MINIMUM = "min_afternoon_nox"
WARM = "May-Sep morning ozone nonattainment"
OUTCOMES = ["hour_rmse_co2_metric_ton", "hour_rmse_nox_lb"]
NET = "net_system_afternoon_nox_lb"
STACK = "stack_afternoon_nox_lb"
GRID = "grid_replacement_afternoon_nox_lb"


def panel(name, frame, identifiers):
    """Put a table panel with its own measures and units into long format."""
    rows = frame.melt(id_vars=identifiers, var_name="measure", value_name="value").dropna(subset=["value"])
    rows.insert(0, "panel", name)
    return rows


def plant_tables(data):
    steady = load_table(data, "fig2_dualblock_consolidation")
    group = ["period", "interior_dwell_h", "mode"]
    heat = "split_minus_mode_heat_rate_mmbtu_per_mwh"
    nox = "split_minus_mode_nox_rate_lb_per_mwh"
    modes = ["hardware_balanced_half_sum", "consolidated_pooled"]
    paired = steady[
        steady.row_type.eq("plant_paired")
        & steady.support.eq("all_three_orientations")
        & steady["mode"].isin(modes)
    ]
    means = paired.groupby(group).agg(
        cells=("matched_cells", "sum"),
        plants=("plant_code", "size"),
        plants_with_heat_penalty=(heat, lambda x: (x > 0).sum()),
        **{heat: (heat, "mean"), nox: (nox, "mean")},
    )
    draws = steady[steady.row_type.eq("plant_paired_bootstrap")].groupby(group)[[heat, nox]]
    for q, suffix in [(0.025, "_ci_low"), (0.975, "_ci_high")]:
        means = means.join(draws.quantile(q).add_suffix(suffix), validate="one_to_one")
    holding = panel("Matched plants", means.reset_index(), group)
    extended = steady[steady.row_type.eq("Equal-plant summary") & steady.period.eq("2025–2026 Q3")]
    ids = ["period", "interior_dwell_h", "outcome"]
    estimates = [
        "cells",
        "plants",
        "parents",
        "equal_plant_median",
        "parent_cluster_ci_lo",
        "parent_cluster_ci_hi",
    ]
    s1 = pd.concat([holding, panel("Extended period", extended[ids + estimates], ids)], ignore_index=True)

    cooling = load_table(data, "fig3_empirical_cooling_fe")
    cooling = cooling[
        cooling.row_type.eq("within_block_fe_band")
        & cooling.period.eq("2022 Q1–2026 Q3")
        & cooling.min_events_per_block_band.eq(3)
    ]
    ids = ["comparison", "cooling_band"]
    estimates = ["events", "reference_events", "blocks", "parents"]
    for outcome in ["heat_mmbtu", "co2_metric_ton", "nox_lb"]:
        estimates.extend(
            prefix + outcome for prefix in ("median_within_delta_", "delta_ci_low_", "delta_ci_high_")
        )
    s2 = cooling[ids + estimates]
    starts = s2[
        s2.cooling_band.eq("73+")
        & s2.comparison.isin(
            ["within_block_1_to_2", "0_to_1_without_observed_active_sibling", "cross_block_0_to_1"]
        )
    ]
    pairs = load_table(data, "fig3_matched_pairs_all")
    mid = pairs[pairs.duration_h.between(6, 8)]
    solar = mid[mid.entry_period.eq("morning_06_12") & mid.solar_regime.eq("S4_ge25pct")]
    comparisons = []
    for sample, rows in [
        ("All matched pairs", pairs),
        ("6–8 h", mid),
        ("Historical 6–8 h", mid[mid.cohort.eq("historical")]),
        ("High-solar morning 6–8 h", solar),
        ("Historical high-solar morning 6–8 h", solar[solar.cohort.eq("historical")]),
    ]:
        comparisons.append(
            dict(
                sample=sample,
                pairs=len(rows),
                parents=rows.parent_group_id.nunique(),
                co2_savings_nox_penalty=((rows.delta_co2_metric_ton < 0) & (rows.delta_nox_lb > 0)).sum(),
                median_delta_co2_metric_ton=rows.delta_co2_metric_ton.median(),
                median_delta_nox_lb=rows.delta_nox_lb.median(),
            )
        )
    primary = holding[holding.interior_dwell_h.eq(4) & holding["mode"].eq("hardware_balanced_half_sum")]
    main = pd.concat(
        [
            primary,
            panel("Cold starts", starts, ids),
            panel("Matched episodes", pd.DataFrame(comparisons), ["sample"]),
        ]
    )
    return {"1": main, "S1": s1, "S2": s2}


def prediction_tables(data):
    trajectories = load_table(data, "fig5_prospective_benchmark")
    bench = trajectories[
        trajectories.scope.eq("Complete trajectories") & trajectories.variant.ne("zero_shot")
    ]
    ids = ["cohort", "season_filter", "variant", "model_name"]
    s3 = bench[ids + OUTCOMES]
    widths = ["median_co2_full_width_t", "median_nox_full_width_lb"]
    grey = bench[bench.model_name.eq(MODEL)]
    s4 = grey[ids + ["tasks", "parents"] + widths].assign(
        task_joint_coverage_pct=100 * grey.task_joint_coverage,
        parent_weighted_joint_coverage_pct=100 * grey.parent_weighted_joint_coverage,
        median_nox_full_width_kg=grey.median_nox_full_width_lb * 0.45359237,
    )

    owners = load_table(data, "fig5_parent_level_adaptation_32")
    owners = owners[owners.scope.eq("Complete trajectories")]
    paired = []
    for (year, season), group in owners.groupby(["year", "season_filter"]):
        for channel in OUTCOMES:
            wide = group.pivot(index="parent_id", columns="model_name", values="rolling_30_day_" + channel)
            models = [MODEL, "config_graph_spline", "catboost"]
            if len(wide) != 32 or not wide[models].notna().nunique(axis=1).eq(1).all():
                raise ValueError(
                    "Owner comparisons require the same measured trajectories for all three models"
                )
            matched = wide[models].dropna()
            own = group[group.model_name.eq(MODEL)].set_index("parent_id")
            for other in ["config_graph_spline", "catboost", "zero_shot_matched"]:
                if other == "zero_shot_matched":
                    diff = (own["rolling_30_day_" + channel] - own["zero_shot_matched_" + channel]).dropna()
                else:
                    diff = matched[MODEL] - matched[other]
                paired.append(
                    dict(
                        year=year,
                        season_filter=season,
                        outcome=channel,
                        comparison=other,
                        parents=len(diff),
                        lower_rmse=(diff < 0).sum(),
                        signed_rank_p=wilcoxon(diff, method="exact").pvalue,
                    )
                )
    regret = load_table(data, "fig5_decision_regret")
    regret = regret[regret.scope.eq("Shutdown minus keep") & regret.variant.ne("zero_shot")]
    loss = "parent_weighted_regret_nox_lb"
    frozen = regret[regret.variant.eq("frozen") & regret.season_filter.eq("all")]
    pooled = [
        {"model_name": model, loss: np.average(group[loss], weights=group.tasks)}
        for model, group in frozen.groupby("model_name")
    ]
    main = pd.concat(
        [
            panel("Trajectory error", s3, ids),
            panel(
                "Rolling owner comparisons",
                pd.DataFrame(paired),
                ["year", "season_filter", "outcome", "comparison"],
            ),
            panel("Shutdown regret", regret[ids + [loss]], ids),
            panel("Seen owners, pooled", pd.DataFrame(pooled), ["model_name"]),
        ]
    )
    return {"2": main, "S3": s3, "S4": s4}


def dispatch_tables(data):
    screening = pd.read_json(Path(data) / "screening_by_stratum.json")
    counts = [
        "overlap_lt24h",
        "missing_catalog_or_history",
        "hold_below_mol_forced_trough",
        "hold_self_reserve_headroom_only",
        "hold_above_nominal_capacity",
        "no_feasible_excursion",
        "accepted",
    ]
    totals = (
        screening[screening.stratum.ne("all")].groupby("regime_slice")[counts + ["settled_candidates"]].sum()
    )
    if not totals[counts].sum(axis=1).equals(totals.settled_candidates):
        raise ValueError("Screening dispositions do not sum to the number of candidate windows")
    raw_fleet = load_table(data, "fig6_same_service_pareto_milp")
    fleet = raw_fleet[raw_fleet.period.eq("all_2025_2026q3")]
    keys = ["regime_slice", "boundary", "stratum", "topology_group"]
    service = ["windows", "plants", "parents", "delivered_gwh"]
    levels = ["co2_ton", STACK, GRID, NET]
    base = fleet[fleet.policy.eq("Fuel-Min")].set_index(keys)
    schedules = fleet[keys + ["policy"] + service + ["changed_windows", "heat_mmbtu"] + levels].copy()
    baseline = base.loc[pd.MultiIndex.from_frame(schedules[keys]), ["heat_mmbtu"] + levels]
    schedules["delta_heat_mmbtu"] = schedules.heat_mmbtu - baseline.heat_mmbtu.to_numpy()
    for col in levels:
        schedules["delta_" + col] = schedules[col] - baseline[col].to_numpy()
    schedules["changed_share_pct"] = 100 * schedules.changed_windows / schedules.windows
    schedules["co2_change_pct"] = 100 * (schedules.co2_ton / baseline.co2_ton.to_numpy() - 1)
    schedules["delta_stack_nox_pct"] = np.where(
        baseline[STACK].to_numpy() > 0, 100 * schedules["delta_" + STACK] / baseline[STACK].to_numpy(), np.nan
    )
    schedules["delta_net_nox_pct"] = np.where(
        baseline[NET].to_numpy() > 0, 100 * schedules["delta_" + NET] / baseline[NET].to_numpy(), np.nan
    )
    schedules["delta_co2_ci_low_ton"] = fleet["mean_delta_co2_ci_low"].to_numpy() * schedules.windows
    schedules["delta_co2_ci_high_ton"] = fleet["mean_delta_co2_ci_high"].to_numpy() * schedules.windows
    schedules["delta_net_nox_ci_low_lb"] = fleet["mean_delta_system_nox_ci_low"].to_numpy() * schedules.windows
    schedules["delta_net_nox_ci_high_lb"] = fleet["mean_delta_system_nox_ci_high"].to_numpy() * schedules.windows
    schedules["delta_net_nox_lb_per_changed_window"] = np.where(
        schedules.changed_windows > 0, schedules["delta_" + NET] / schedules.changed_windows, np.nan
    )
    schedules["avg_fuel_abatement_usd_per_short_ton"] = np.where(
        schedules["delta_" + NET] < 0,
        (schedules.delta_heat_mmbtu * 4.50) / (-schedules["delta_" + NET] / 2000.0),
        np.nan,
    )
    zero = evaluate_zero_import_parity(
        fleet[fleet.regime_slice.eq("full_market_fleet") & fleet.stratum.eq(WARM)]
    )
    internal = (
        schedules.boundary.eq("same_plant_internal")
        & schedules.regime_slice.eq("full_market_fleet")
        & schedules.stratum.eq(WARM)
    )
    ratio = zero.loc["dual_block", "changed_share"] / zero.loc["single_block", "changed_share"]
    schedules.loc[
        internal & schedules.policy.eq(MINIMUM) & schedules.topology_group.eq("all"),
        "dual_to_single_changed_share_ratio",
    ] = ratio

    # Table S5b: four-regime zero-import parity sensitivity across pooled and yearly slices
    zi = raw_fleet[
        raw_fleet.boundary.eq("same_plant_internal")
        & raw_fleet.stratum.eq(WARM)
        & raw_fleet.topology_group.isin(["dual_block", "single_block"])
    ].copy()
    if (zi.imported_gross_mwh.abs() > 1e-9).any() or (zi[GRID].abs() > 1e-9).any():
        raise ValueError("Zero-import Table S5b rows contain nonzero grid imports")
    zi_keys = ["period", "regime_slice", "topology_group"]
    zi_base = zi[zi.policy.eq("Fuel-Min")].set_index(zi_keys)
    zi_ref = zi_base.loc[pd.MultiIndex.from_frame(zi[zi_keys]), ["co2_ton", NET]]
    s5b = zi[
        zi_keys
        + [
            "policy",
            "eligible_windows",
            "windows",
            "plants",
            "parents",
            "changed_windows",
            "delivered_gwh",
            "co2_ton",
            NET,
            "mean_delta_system_nox_ci_low",
            "mean_delta_system_nox_ci_high",
        ]
    ].copy()
    s5b["feasibility_pct"] = 100 * s5b.windows / s5b.eligible_windows
    s5b["changed_share_pct"] = 100 * s5b.changed_windows / s5b.windows
    s5b["delta_co2_ton"] = s5b.co2_ton - zi_ref.co2_ton.to_numpy()
    s5b["delta_net_nox_lb"] = s5b[NET] - zi_ref[NET].to_numpy()
    s5b["abatement_lb_per_gwh"] = -s5b.delta_net_nox_lb / s5b.delivered_gwh
    s5b["marginal_co2_t_per_lb_nox"] = np.where(
        s5b.delta_net_nox_lb < 0, s5b.delta_co2_ton / (-s5b.delta_net_nox_lb), np.nan
    )
    w26 = zi_base.xs("2026Q1-Q3", level="period")["windows"]
    w_all = zi_base.xs("all_2025_2026q3", level="period")["windows"]
    share26 = (100 * w26 / w_all).rename("share_2026_pct")
    s5b["share_2026_pct"] = np.nan
    pooled_mask = s5b.period.eq("all_2025_2026q3")
    s5b.loc[pooled_mask, "share_2026_pct"] = share26.reindex(
        pd.MultiIndex.from_frame(s5b.loc[pooled_mask, ["regime_slice", "topology_group"]])
    ).to_numpy()

    ids = ["regime_slice", "topology_group"]
    service_rows = base.reset_index().query("boundary == 'ba_cems_marginal' and stratum == 'all'")
    s5 = pd.concat(
        [
            panel("Candidate dispositions", totals.reset_index(), ["regime_slice"]),
            panel("Delivered service", service_rows[ids + service], ids),
        ]
    )
    return {"3a": schedules, "S5": s5, "S5b": s5b}


def replay_table(data):
    keys = ["window", "policy", "scoring_model"]
    rows = load_table(
        data,
        "figS6_milp_cross_oracle_regret",
        columns=keys + ["optimizer", "priced_objective", "replay_regret"],
    )
    regret = rows.priced_objective - rows.groupby(keys).priced_objective.transform("min")
    if not np.allclose(regret, rows.replay_regret, rtol=0, atol=5e-9):
        raise ValueError("Replay regret differs from the excess objective on the shared schedule menu")
    summary = (
        regret.groupby([rows.optimizer, rows.scoring_model, rows.policy])
        .agg(windows="size", mean_regret="mean")
        .reset_index()
    )
    window_sets = rows.groupby(["optimizer", "scoring_model", "policy"])["window"].agg(
        lambda s: frozenset(s) if s.is_unique else None
    )
    if (
        len(summary) != 256
        or not summary.windows.eq(2537).all()
        or window_sets.isna().any()
        or window_sets.nunique() != 1
    ):
        raise ValueError("Each optimizer and scoring model must cover the same unique 2,537 windows per policy")
    summary["regret_unit"] = np.where(summary.policy.eq(MINIMUM), "lb NOx/window", "USD/window")
    return summary


def policy_tables(data):
    policies = load_table(data, "fig6_pareto_frontier_dr")
    policies = policies[policies.aux_scaling.eq("net_gross_aligned") & policies.stratum.eq("all")].copy()
    if not np.allclose(policies[STACK] + policies[GRID], policies[NET], rtol=0, atol=5e-10):
        raise ValueError("Stack and replacement mass do not sum to system emissions")
    keys = ["period", "scope"]
    base = policies[policies.policy.eq("Reported")].set_index(keys)
    reported = base.loc[pd.MultiIndex.from_frame(policies[keys])]
    main = policies[keys + ["policy", "used", "parents", STACK, GRID, NET]].copy()
    # NOx gains are Reported - Policy, so negating reverses the CI bounds.
    for col in (STACK, GRID, NET):
        main["abatement_gain_" + col] = reported[col].to_numpy() - policies[col]
    main["extra_onsite_co2_metric_ton"] = (
        policies.stack_co2_metric_ton - reported.stack_co2_metric_ton.to_numpy()
    )
    main["delta_ci_low"] = -policies.delta_ci_high
    main["delta_ci_high"] = -policies.delta_ci_low

    owner = load_table(data, "fig6_tmle_bootstrap_and_parents")
    keys = ["scope", "aux_scaling", "policy"]
    parent_rows = owner[owner.row_type.eq("parent_summary")].groupby(keys)
    summaries = owner[
        owner.row_type.isin(["randomization_summary", "precision_randomization_summary", "paired_contrast"])
    ].copy()
    for i, row in summaries.iterrows():
        key = tuple(row[keys])
        if key not in parent_rows.groups:
            continue
        parents = parent_rows.get_group(key)
        if len(parents) != row.parents:
            raise ValueError("Owner counts differ between the inference and parent tables")
        for topology, group in parents.groupby("topology"):
            weights = None
            if row.row_type == "precision_randomization_summary":
                weights = kish_weights(group.n_entries, row.pooled_icc)
            summaries.loc[i, topology + "_gain"] = np.average(-group.delta_reported_net, weights=weights)
    have_gains = summaries.dual_gain.notna() & summaries.single_gain.notna()
    if not np.allclose(
        (summaries.dual_gain - summaries.single_gain)[have_gains],
        summaries.contrast_dual_minus_single[have_gains],
        atol=1e-9,
        rtol=0,
    ):
        raise ValueError("Topology-specific gains disagree with the owner contrast")
    ids = keys + ["row_type"]
    cols = [
        "n_entries",
        "parents",
        "dual_parents",
        "dual_entries",
        "single_entries",
        "dual_gain",
        "single_gain",
        "contrast_dual_minus_single",
        "reported_p_studentized",
        "reported_p_exact",
        "reported_p_permutation",
        "contrast_t_low",
        "contrast_t_high",
        "contrast_studentized_low",
        "contrast_studentized_high",
        "contrast_bootstrap_low",
        "contrast_bootstrap_high",
        "pooled_icc",
    ]
    s7 = pd.concat(
        [
            panel("Policy contrasts", main, ["period", "scope", "policy"]),
            panel("Owner inference", summaries[ids + cols], ids),
        ]
    )
    return {"3b": main, "S7": s7}


def reproduce_tables(data_dir):
    return {
        **plant_tables(data_dir),
        **prediction_tables(data_dir),
        **dispatch_tables(data_dir),
        **policy_tables(data_dir),
        "S6": replay_table(data_dir),
    }


def export_tables(data_dir, out_dir):
    """Write one CSV per numbered table and return the paths in manuscript order."""
    tables = reproduce_tables(data_dir)
    directory = Path(out_dir) / "tables"
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for number in ("1", "2", "3a", "3b", "S1", "S2", "S3", "S4", "S5", "S5b", "S6", "S7"):
        path = directory / f"table_{number}.csv"
        tables[number].to_csv(path, index=False)
        paths[number] = path
    return paths
