"""Compare the exported CSV cells with the published values at their printed precision."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ccgt_dispatch.tables import GRID, MINIMUM, MODEL, NET, OUTCOMES, STACK, WARM, export_tables

MODELS = [MODEL, "config_graph_spline", "local_grey_box", "catboost", "static_plant", "iso_msg_uc", "wwsis_2"]


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    data = Path(__file__).resolve().parents[1] / "data"
    paths = export_tables(data, tmp_path_factory.mktemp("results"))
    assert set(paths) == {"1", "2", "3a", "3b", "S1", "S2", "S3", "S4", "S5", "S6", "S7"}
    return {number: pd.read_csv(path, float_precision="round_trip") for number, path in paths.items()}


def panel_rows(frame, name, keys):
    return frame[frame.panel.eq(name)].pivot(index=keys, columns="measure", values="value").sort_index()


def check(label, actual, expected, precision=0):
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)
    assert actual.shape == expected.shape, label
    scale = 10.0 ** np.asarray(precision)
    # Manuscript cells round decimal ties away from zero. Allow for binary
    # representation of a half-unit in the last printed place.
    magnitude = np.abs(actual * scale)
    rounded = np.floor(magnitude + 0.5 + 8 * np.spacing(magnitude))
    np.testing.assert_allclose(np.copysign(rounded, actual) / scale, expected, rtol=0, atol=0, err_msg=label)


def test_plant_tables(tables):
    matched = panel_rows(tables["S1"], "Matched plants", ["interior_dwell_h", "mode"])
    h, n = "split_minus_mode_heat_rate_mmbtu_per_mwh", "split_minus_mode_nox_rate_lb_per_mwh"
    for dwell, mode, support, values, intervals in [
        (
            2,
            "hardware_balanced_half_sum",
            [82, 12, 10],
            [0.2196, 0.00687],
            [0.1399, 0.2883, 0.00386, 0.01104],
        ),
        (4, "hardware_balanced_half_sum", [55, 8, 7], [0.1722, 0.00662], [0.0775, 0.2691, 0.00189, 0.01119]),
        (4, "consolidated_pooled", [55, 8, 7], [0.1756, 0.00686], [0.0762, 0.2769, 0.00165, 0.01186]),
        (6, "hardware_balanced_half_sum", [28, 6, 6], [0.1618, 0.00490], None),
    ]:
        row = matched.loc[dwell, mode]
        check("S1 matched plants", row[["cells", "plants", "plants_with_heat_penalty"]], support)
        check("S1 split minus consolidated", row[[h, n]], values, [4, 5])
        if intervals:
            check(
                "S1 bootstrap intervals",
                row[[k + suffix for k in (h, n) for suffix in ("_ci_low", "_ci_high")]],
                intervals,
                [4, 4, 5, 5],
            )
    ext = panel_rows(tables["S1"], "Extended period", ["outcome", "interior_dwell_h"]).reset_index()
    for outcome, results in {
        "hr_exact_hardware_balanced": [
            [48, 7, 6, 0.1638, 0.1183, 0.2901],
            [36, 6, 5, 0.1475, 0.1226, 0.2330],
            [20, 4, 4, 0.1619, 0.1126, 0.2235],
        ],
        "hr": [
            [168, 10, 9, 0.1697, 0.1511, 0.2997],
            [118, 9, 8, 0.1764, 0.1363, 0.2408],
            [65, 8, 8, 0.1833, 0.0967, 0.1914],
        ],
        "nox_lb": [
            [168, 10, 9, 0.95, 0.40, 5.20],
            [118, 9, 8, 0.60, 0.50, 6.13],
            [65, 8, 8, -0.40, -2.03, 0.35],
        ],
    }.items():
        rows = ext[ext.outcome.eq(outcome)].sort_values("interior_dwell_h")
        cols = [
            "cells",
            "plants",
            "parents",
            "equal_plant_median",
            "parent_cluster_ci_lo",
            "parent_cluster_ci_hi",
        ]
        digits = 2 if outcome == "nox_lb" else 4
        check("S1 extended " + outcome, rows[cols], results, [0, 0, 0, digits, digits, digits])
    cold = tables["S2"].query("cooling_band == '73+'").set_index("comparison")
    for family, values in {
        "within_block_1_to_2": [124, 74, 43.72, 2.44, 41.11, 29.86, 60.28],
        "0_to_1_without_observed_active_sibling": [92, 64, 16.42, 0.92, 25.15, 18.70, 40.19],
        "cross_block_0_to_1": [25, 11, -7.18, -0.40, 34.37, 11.75, 77.97],
        "within_block_2_to_3": [21, 16, 60.01, 2.73, 2.63, -7.80, 77.00],
    }.items():
        cols = [
            "blocks",
            "parents",
            "median_within_delta_heat_mmbtu",
            "median_within_delta_co2_metric_ton",
            "median_within_delta_nox_lb",
            "delta_ci_low_nox_lb",
            "delta_ci_high_nox_lb",
        ]
        check("S2 " + family, cold.loc[family, cols], values, [0, 0, 2, 2, 2, 2, 2])
    starts = panel_rows(tables["1"], "Cold starts", ["comparison"])
    first = starts.loc[
        ["within_block_1_to_2", "0_to_1_without_observed_active_sibling", "cross_block_0_to_1"]
    ]
    check("Table 1 cold starts", first.events, [2264, 2062, 204])
    check("Table 1 hot starts", first.reference_events.iloc[:2], [5650, 4027])
    check(
        "Table 1 heat intervals",
        first[["delta_ci_low_heat_mmbtu", "delta_ci_high_heat_mmbtu"]],
        [[8.70, 94.05], [-3.05, 52.65], [-45.59, 51.01]],
        2,
    )
    episodes = panel_rows(tables["1"], "Matched episodes", ["sample"])
    hist = episodes.loc["Historical 6–8 h"]
    solar = episodes.loc["High-solar morning 6–8 h"]
    hist_solar = episodes.loc["Historical high-solar morning 6–8 h"]
    check(
        "Table 1 pairs",
        [
            episodes.loc["All matched pairs", "pairs"],
            episodes.loc["6–8 h", "pairs"],
            hist.pairs,
            hist.co2_savings_nox_penalty,
            solar.pairs,
            solar.co2_savings_nox_penalty,
            hist_solar.co2_savings_nox_penalty,
            solar.parents,
            hist_solar.parents,
        ],
        [555, 213, 205, 145, 15, 14, 14, 7, 6],
    )
    check(
        "Table 1 paired medians",
        hist[["median_delta_co2_metric_ton", "median_delta_nox_lb"]],
        [-61.75, 46.58],
        2,
    )


@pytest.mark.parametrize(
    "cohort,season,variant,rmse",
    [
        (
            "2025 seen", "all", "frozen",
            [
                [8.85, 21.36], [8.74, 22.1], [8.75, 22.3], [11.75, 22.77],
                [10.14, 24.79], [10.02, 21.77], [12.13, 24.39],
            ],
        ),
        (
            "2025 seen", "may_sep", "frozen",
            [
                [8.33, 16.08], [8.28, 16.66], [8.29, 16.91], [11.9, 18.13],
                [10.17, 20.53], [9.91, 16.94], [12.19, 20.17],
            ],
        ),
        (
            "2026Q1–Q3 seen", "all", "frozen",
            [
                [9.51, 34.78], [9.51, 35.97], [9.51, 36.0], [12.02, 36.15],
                [10.07, 37.21], [9.89, 35.2], [13.81, 36.98],
            ],
        ),
        (
            "2026Q1–Q3 seen", "may_sep", "frozen",
            [
                [8.14, 34.38], [8.21, 35.71], [8.21, 35.74], [11.16, 36.05],
                [8.75, 36.99], [8.77, 35.06], [13.13, 36.87],
            ],
        ),
        (
            "2025 unseen", "all", "zero_shot_matched",
            [
                [11.86, 38.62], [12.01, 45.46], [12.04, 45.77], [10.37, 36.06],
                [11.74, 49.85], [16.76, 119.17], [16.5, 127.05],
            ],
        ),
        (
            "2025 unseen", "all", "january_30_day",
            [
                [10.62, 33.74], [9.96, 32.85], [10.18, 33.4], [10.55, 31.52],
                [8.99, 32.65], [10.04, 49.31], [10.16, 52.48],
            ],
        ),
        (
            "2025 unseen", "all", "rolling_30_day",
            [
                [5.33, 30.28], [5.66, 32.28], [5.75, 32.75], [6.27, 30.35],
                [6.69, 32.15], [8.04, 50.45], [8.43, 53.98],
            ],
        ),
        (
            "2025 unseen", "may_sep", "zero_shot_matched",
            [
                [12.09, 36.41], [12.31, 43.74], [12.35, 44.11], [10.75, 33.22],
                [12.04, 48.18], [17.35, 124.41], [17.18, 131.98],
            ],
        ),
        (
            "2025 unseen", "may_sep", "january_30_day",
            [
                [10.82, 30.0], [10.4, 29.92], [10.67, 30.64], [10.8, 27.52],
                [9.44, 28.21], [10.31, 48.86], [10.43, 52.04],
            ],
        ),
        (
            "2025 unseen", "may_sep", "rolling_30_day",
            [
                [5.03, 25.28], [5.29, 26.43], [5.35, 26.87], [5.73, 25.78],
                [6.66, 27.25], [7.61, 43.59], [8.03, 46.6],
            ],
        ),
        (
            "2026Q1–Q3 unseen", "all", "zero_shot_matched",
            [
                [11.85, 45.02], [11.8, 53.36], [11.83, 53.75], [10.1, 41.82],
                [11.86, 59.46], [18.23, 135.37], [18.35, 147.0],
            ],
        ),
        (
            "2026Q1–Q3 unseen", "all", "january_30_day",
            [
                [9.08, 46.16], [7.89, 42.49], [7.98, 43.02], [6.85, 39.99],
                [7.25, 39.86], [9.08, 62.57], [9.67, 66.61],
            ],
        ),
        (
            "2026Q1–Q3 unseen", "all", "rolling_30_day",
            [
                [4.9, 37.97], [5.31, 38.57], [5.38, 38.99], [5.68, 38.2],
                [6.01, 39.44], [7.43, 54.43], [8.27, 57.64],
            ],
        ),
        (
            "2026Q1–Q3 unseen", "may_sep", "zero_shot_matched",
            [
                [11.33, 45.21], [11.3, 54.08], [11.34, 54.47], [9.94, 41.5],
                [11.4, 60.72], [18.95, 143.85], [19.1, 156.16],
            ],
        ),
        (
            "2026Q1–Q3 unseen", "may_sep", "january_30_day",
            [
                [9.82, 47.14], [8.46, 41.42], [8.55, 41.97], [6.92, 39.43],
                [7.23, 38.73], [9.5, 64.72], [9.94, 69.14],
            ],
        ),
        (
            "2026Q1–Q3 unseen", "may_sep", "rolling_30_day",
            [
                [4.43, 36.36], [5.0, 36.93], [5.08, 37.37], [5.46, 36.71],
                [5.63, 38.03], [7.04, 51.0], [7.77, 53.6],
            ],
        ),
    ],
)
def test_s3_hourly_rmse(tables, cohort, season, variant, rmse):
    # Each model reports CO2 in metric tons and NOx in pounds, in MODELS order.
    board = tables["S3"].set_index(["cohort", "season_filter", "variant", "model_name"]).sort_index()
    rows = board.loc[(cohort, season, variant)].loc[MODELS, OUTCOMES]
    check("S3 hourly RMSE", rows, rmse, 2)


@pytest.mark.parametrize(
    "cohort,season,variant,expected",
    [
        (
            "2025 seen", "all", "frozen",
            [40725.0, 58.0, 98.2, 97.0, 350.8, 1017.3, 461.0],
        ),
        (
            "2025 seen", "may_sep", "frozen",
            [19622.0, 58.0, 98.7, 97.3, 379.2, 1106.3, 502.0],
        ),
        (
            "2026Q1–Q3 seen", "all", "frozen",
            [31039.0, 58.0, 97.4, 96.5, 367.8, 1090.3, 495.0],
        ),
        (
            "2026Q1–Q3 seen", "may_sep", "frozen",
            [18942.0, 58.0, 97.6, 97.3, 396.9, 1186.3, 538.0],
        ),
        (
            "2025 unseen", "all", "zero_shot_matched",
            [7431.0, 20.0, 93.5, 92.2, 391.3, 1116.3, 506.0],
        ),
        (
            "2025 unseen", "all", "january_30_day",
            [7431.0, 20.0, 90.9, 91.1, 391.3, 1116.3, 506.0],
        ),
        (
            "2025 unseen", "all", "rolling_30_day",
            [7431.0, 20.0, 98.9, 98.8, 387.0, 1102.9, 500.0],
        ),
        (
            "2025 unseen", "may_sep", "zero_shot_matched",
            [3888.0, 20.0, 95.3, 93.4, 437.1, 1259.4, 571.0],
        ),
        (
            "2025 unseen", "may_sep", "january_30_day",
            [3888.0, 20.0, 89.6, 90.0, 437.1, 1259.4, 571.0],
        ),
        (
            "2025 unseen", "may_sep", "rolling_30_day",
            [3888.0, 20.0, 99.2, 99.2, 432.9, 1244.7, 565.0],
        ),
        (
            "2026Q1–Q3 unseen", "all", "zero_shot_matched",
            [5409.0, 20.0, 92.6, 90.4, 383.0, 1072.5, 486.0],
        ),
        (
            "2026Q1–Q3 unseen", "all", "january_30_day",
            [5409.0, 20.0, 95.3, 94.8, 383.0, 1072.5, 486.0],
        ),
        (
            "2026Q1–Q3 unseen", "all", "rolling_30_day",
            [5409.0, 20.0, 98.6, 98.8, 378.1, 1064.0, 483.0],
        ),
        (
            "2026Q1–Q3 unseen", "may_sep", "zero_shot_matched",
            [3709.0, 20.0, 94.2, 92.0, 396.1, 1104.6, 501.0],
        ),
        (
            "2026Q1–Q3 unseen", "may_sep", "january_30_day",
            [3709.0, 20.0, 95.6, 95.3, 396.1, 1104.6, 501.0],
        ),
        (
            "2026Q1–Q3 unseen", "may_sep", "rolling_30_day",
            [3709.0, 20.0, 99.4, 99.0, 390.9, 1090.2, 495.0],
        ),
    ],
)
def test_s4_conformal_coverage(tables, cohort, season, variant, expected):
    coverage = tables["S4"].set_index(["cohort", "season_filter", "variant", "model_name"])
    row = coverage.loc[(cohort, season, variant, MODEL)]
    cols = ["tasks", "parents", "task_joint_coverage_pct", "parent_weighted_joint_coverage_pct",
            "median_co2_full_width_t", "median_nox_full_width_lb", "median_nox_full_width_kg"]
    check("S4 joint coverage and interval widths", row[cols], expected, [0, 0, 1, 1, 1, 1, 0])


def test_prediction_tables(tables):
    keys = ["cohort", "season_filter", "variant", "model_name"]
    main = tables["2"]
    paired = panel_rows(main, "Rolling owner comparisons", ["year", "season_filter", "outcome", "comparison"])
    for year, wins, spline_p, tree_p in [
        (2025, [19, 16, 16], [0.0094, 0.0136], [0.0017, 0.50]),
        (2026, [20, 16, 15], [0.000082, 0.0049], [0.0014, 0.81]),
    ]:
        for j, channel in enumerate(OUTCOMES):
            spline = paired.loc[year, "may_sep", channel, "config_graph_spline"]
            tree = paired.loc[year, "may_sep", channel, "catboost"]
            check("Table 2 paired owner wins", [spline.lower_rmse, spline.parents], [wins[1 + j], 20])
            check(
                "Table 2 spline signed ranks",
                spline.signed_rank_p,
                spline_p[j],
                6 if year == 2026 and j == 0 else 4,
            )
            check("Table 2 tree signed ranks", tree.signed_rank_p, tree_p[j], 4 if j == 0 else 2)
            full = paired.loc[year, "all", channel, "config_graph_spline"]
            check("Table 2 full-season paired owner wins", [full.parents, full.lower_rmse], [20, 17 - j])
            ref = "catboost" if j == 0 else "config_graph_spline"
            assert paired.loc[(year, "all", channel, ref), "signed_rank_p"] <= [0.0037, 0.0107][j] + 0.00005
        zero = paired.loc[year, "may_sep", OUTCOMES[0], "zero_shot_matched"]
        check("Table 2 zero-shot comparison", zero.lower_rmse, wins[0])
    pooled = panel_rows(main, "Seen owners, pooled", ["model_name"])
    check(
        "Table 2 pooled regret",
        pooled.loc[[MODEL, "catboost"], "parent_weighted_regret_nox_lb"],
        [13.1, 41.5],
        1,
    )
    regret = panel_rows(main, "Shutdown regret", keys)
    for year, season, model, variant, target in [
        (2025, "all", MODEL, "rolling_30_day", 21.35),
        (2026, "all", MODEL, "rolling_30_day", 1.53),
        (2026, "may_sep", MODEL, "rolling_30_day", 2.04),
        (2026, "may_sep", "iso_msg_uc", "rolling_30_day", 92.41),
        (2025, "all", MODEL, "zero_shot_matched", 11.51),
        (2026, "all", MODEL, "zero_shot_matched", 46.71),
        (2025, "all", MODEL, "january_30_day", 11.51),
        (2026, "all", MODEL, "january_30_day", 46.71),
        (2026, "all", "iso_msg_uc", "rolling_30_day", 46.71),
    ]:
        cohort = ("2025" if year == 2025 else "2026Q1–Q3") + " unseen"
        check(
            "Table 2 shutdown regret",
            regret.loc[(cohort, season, variant, model), "parent_weighted_regret_nox_lb"],
            target,
            2,
        )


def test_dispatch_tables(tables):
    regimes = ["strict_self_reserve_continuity", "full_market_fleet"]
    totals = panel_rows(tables["S5"], "Candidate dispositions", ["regime_slice"])
    service = panel_rows(tables["S5"], "Delivered service", ["regime_slice", "topology_group"])
    reasons = [
        "overlap_lt24h",
        "missing_catalog_or_history",
        "hold_below_mol_forced_trough",
        "hold_self_reserve_headroom_only",
        "hold_above_nominal_capacity",
        "no_feasible_excursion",
        "accepted",
    ]
    check(
        "S5 dispositions",
        totals.loc[regimes, reasons + ["settled_candidates"]],
        [
            [11576, 4288, 78663, 13570, 9049, 25993, 2537, 145676],
            [103143, 4288, 109, 0, 8695, 0, 29441, 145676],
        ],
    )
    check("S5 reconciliation", totals[reasons].sum(axis=1), totals.settled_candidates)
    fleet = tables["3a"]

    def policy_table(boundary, stratum, topology="all", regime="full_market_fleet"):
        return fleet[
            fleet.regime_slice.eq(regime)
            & fleet.boundary.eq(boundary)
            & fleet.stratum.eq(stratum)
            & fleet.topology_group.eq(topology)
        ].set_index("policy")

    policies = ["$5,000/ton", "$15,000/ton", "$40,000/ton", MINIMUM]
    for stratum, support, shares, mass, stack, solar in [
        (
            "all",
            [29441, 101, 70],
            [1.8, 4.2, 7.6, 40.0],
            [-56365, -117697, -225262, -468135],
            [-42.2, -96.9, -200.9, -415.6],
            [-157.9, -308.6],
        ),
        (
            WARM,
            [5536, 37, 30],
            [2.5, 4.9, 9.4, 43.6],
            [-18975, -37227, -71032, -109922],
            [-18.7, -37.2, -72.9, -139.398],
            [-54.7, -76.5],
        ),
    ]:
        table = policy_table("ba_cems_marginal", stratum)
        base = table.loc["Fuel-Min"]
        check("3a fleet support", base[["windows", "plants", "parents"]], support)
        rows = table.loc[policies]
        check("3a changed share", rows.changed_share_pct, shares, 1)
        check(
            "3a changed windows at minimum NOx",
            rows.changed_windows.iloc[-1],
            11786 if stratum == "all" else 2414,
        )
        check("3a system mass", rows["delta_" + NET], mass)
        check("3a stack mass", (rows["delta_" + STACK]) / 1000, stack, [1, 1, 1, 3 if stratum == WARM else 1])
        table = policy_table("high_solar_curtailment", stratum)
        changed = table.loc[policies[1:3]]
        check("3a curtailed-solar replacement", (changed["delta_" + NET]) / 1000, solar, 1)
        if stratum == "all":
            assert changed.co2_change_pct.max() < 0.028
            check("3a curtailed-solar share", changed.changed_share_pct, [3.4, 6.5], 1)
    for topo, expected in [("dual_block", [5574, 15, 108.29]), ("single_block", [23867, 86, 284.46])]:
        row = service.loc[regimes[1], topo]
        check("S5 service", [row.windows, row.plants, row.delivered_gwh / 1000], expected, [0, 0, 2])
    check("S5 strict plants", service.loc[(regimes[0], "all"), "plants"], 30)
    check("S5 forced troughs", service.loc[("forced_deep_trough_cycling", "all"), "windows"], 20009)
    deep = policy_table("ba_cems_marginal", "all", "dual_block", "forced_deep_trough_cycling")
    base = deep.loc["Fuel-Min"]
    check("3a deep-trough support", base[["windows", "plants", "parents"]], [3895, 15, 13])
    rows = deep.loc[["$5,000/ton", "$15,000/ton", "$25,000/ton"]]
    check("3a deep-trough CO2", rows.delta_co2_ton, [-174.3, -326.9, -235.8], 1)
    check("3a deep-trough NOx", rows["delta_" + NET], [-2177, -7113, -12142])
    check("3a deep-trough share", rows.changed_share_pct, [3.3, 7.4, 9.6], 1)
    extras = deep.loc[["$10,000/ton", "$40,000/ton"]]
    check("3a deep-trough sensitivities", extras.delta_co2_ton, [-188.7, 357.8], 1)
    check("3a deep-trough sensitivities", extras["delta_" + NET], [-4694, -21245])
    internal = fleet[
        fleet.regime_slice.eq(regimes[1])
        & fleet.stratum.eq(WARM)
        & fleet.boundary.eq("same_plant_internal")
        & fleet.policy.eq(MINIMUM)
    ].set_index("topology_group")
    zi = internal.loc[["dual_block", "single_block"]]
    check("3a zero-import support", zi[["windows", "changed_windows"]], [[103, 90], [57, 12]])
    check("3a zero-import NOx", zi["delta_" + NET], [-2613.4, -352.4], 1)
    check("3a zero-import CO2", zi.delta_co2_ton, [3047.4, 274.1], 1)
    check("3a shift ratio", internal.loc["all", "dual_to_single_changed_share_ratio"], 4.15, 2)
    for idx, topo in enumerate(("dual_block", "single_block")):
        table = policy_table("same_plant_internal", WARM, topo).loc[policies[1:]]
        check(
            "3a internal schedule shares",
            table.changed_share_pct,
            [[11.7, 22.3, 87.4], [1.8, 3.5, 21.1]][idx],
            1,
        )


@pytest.mark.parametrize(
    "optimizer,regrets",
    [
        (
            "EquivGrey-Net Epigraph MILP",
            [[0.0, 0.0], [402.85, 4.7], [536.57, 4.45], [1820.58, 16.07]],
        ),
        (
            "EquivGrey-Net Full-Replay MILP",
            [[0.0, 0.0], [402.85, 4.7], [536.57, 4.45], [1820.58, 16.07]],
        ),
        (
            "EquivGrey-Net GCM-Proxy LP",
            [[228.88, 0.44], [973.67, 8.93], [308.43, 4.79], [2397.46, 16.66]],
        ),
        (
            "ConfigGraph-Spline",
            [[194.87, 2.64], [0.0, 0.0], [375.73, 3.37], [2011.82, 16.71]],
        ),
        (
            "Proportional EquivGrey-Net",
            [[467.75, 1.66], [988.28, 2.39], [1364.03, 3.52], [1349.12, 18.25]],
        ),
        (
            "Matched-Menu CatBoost",
            [[582.49, 25.81], [1163.98, 28.45], [1229.84, 22.93], [0.0, 0.0]],
        ),
        (
            "Proportional CatBoost",
            [[669.43, 17.35], [1195.34, 16.81], [1479.75, 14.55], [1097.43, 12.13]],
        ),
        (
            "ISO MSG-UC",
            [[500.27, 6.25], [1101.74, 7.95], [0.0, 0.0], [2568.99, 19.52]],
        ),
    ],
)
def test_s6_replay_regret(tables, optimizer, regrets):
    replay = tables["S6"].set_index(["optimizer", "scoring_model", "policy"]).sort_index()
    assert len(replay) == 256
    assert replay.windows.eq(2537).all()
    oracles = ["EquivGrey-Net", "ConfigGraph-Spline", "ISO MSG-UC", "CatBoost"]
    for oracle, expected in zip(oracles, regrets, strict=True):
        rows = replay.loc[(optimizer, oracle), "mean_regret"].loc[["$5,000/ton", MINIMUM]]
        check(f"S6 {optimizer} scored by {oracle}: USD/window and lb NOx/window", rows, expected, 2)


def test_observational_tables(tables):
    table = tables["3b"]
    hold_values = [
        (2025, "all", 112308, 287.50, -34.23, -44.62, -23.67),
        (2025, "dual", 24826, 591.09, -70.52, -97.59, -48.25),
        (2025, "single", 87482, 201.35, -23.93, -32.54, -15.54),
        (2026, "all", 77009, 288.29, -30.40, -42.22, -18.61),
        (2026, "dual", 18588, 550.34, -63.63, -98.51, -39.72),
        (2026, "single", 58421, 204.91, -19.82, -30.89, -9.28),
    ]
    minimum_values = {
        (2025, "all"): [-2.80],
        (2026, "all"): [2.05],
        (2025, "dual"): [-43.29, 583.51, 34.81, -75.98, -23.58],
        (2025, "single"): [8.69, 198.22, 35.75, -0.97, 18.34],
        (2026, "dual"): [-22.29, 543.66, 48.03, -64.90, 3.80],
        (2026, "single"): [9.80, 202.55, 31.98, -4.53, 22.27],
    }
    total = 0
    for year, scope, n, level, delta, lo, hi in hold_values:
        rows = table[table.period.eq(year) & table.scope.eq(scope)].set_index("policy")
        hold, minimum = rows.loc["Always Hold"], rows.loc[MINIMUM]
        np.testing.assert_allclose(rows[STACK] + rows[GRID], rows[NET], rtol=0, atol=5e-10)
        check(
            "3b and S7 Hold",
            [
                hold.used,
                hold[STACK],
                hold[GRID],
                hold["change_" + NET],
                hold.delta_ci_low,
                hold.delta_ci_high,
            ],
            [n, level, 0, delta, lo, hi],
            [0, 2, 9, 2, 2, 2],
        )
        v = minimum_values[year, scope]
        check(
            "S7 minimum-emission policy",
            [
                minimum["change_" + NET],
                minimum[STACK],
                minimum[GRID],
                minimum.delta_ci_low,
                minimum.delta_ci_high,
            ][: len(v)],
            v,
            2,
        )
        if scope == "all":
            total += int(hold.used)
            check(
                "3b and S7 system components",
                [
                    hold.parents,
                    hold["change_" + STACK],
                    hold["change_" + GRID],
                    hold.change_stack_co2_metric_ton,
                ],
                [73, 3.09, -37.32, 329.0] if year == 2025 else [72, 4.90, -35.30, 309.5],
                [0, 2, 2, 1],
            )
        if scope == "dual":
            check(
                "3b dual components",
                [hold["change_" + STACK], hold["change_" + GRID]],
                [9.98, -80.50] if year == 2025 else [9.74, -73.37],
                2,
            )
    owner = panel_rows(tables["S7"], "Owner inference", ["scope", "aux_scaling", "policy", "row_type"])
    net, unscaled = "net_gross_aligned", "unscaled_continuity"
    for scope, basis, weighted, counts, contrast, pvals, cis in [
        (
            "full_fleet",
            net,
            True,
            [73, 13, 93815],
            [-31.90, -6.43],
            [0.1554, 0.6621],
            [[-74.76, 10.97], [-32.07, 19.21]],
        ),
        (
            "full_fleet",
            net,
            False,
            [73, 13, 93815],
            [-33.84, -18.06],
            [0.0442, 0.5153],
            [[-81.75, 14.07], None],
        ),
        (
            "full_fleet",
            unscaled,
            True,
            [73, 13, 93815],
            [-29.25, -6.74],
            [0.1946, 0.6548],
            [[-71.85, 13.34], None],
        ),
        (
            "full_fleet_topology_clusters",
            net,
            True,
            [80, 13, 93815],
            [-37.49, 5.00],
            [0.1050, 0.7370],
            [[-82.38, 7.40], None],
        ),
        (
            "nonattainment",
            net,
            False,
            [33, 4, 35712],
            [-52.89, -1.98],
            [0.0194, 0.8726],
            [[-193.72, 87.94], [-26.69, 22.73]],
        ),
        (
            "nonattainment_disjoint_parents",
            net,
            False,
            [31, 3, 32600],
            [-57.93, -8.21],
            [0.0578, 0.5255],
            [[-325.02, 209.16], [-30.15, 13.74]],
        ),
    ]:
        for i, policy in enumerate(("$5,000/ton", MINIMUM)):
            method = "precision_randomization_summary" if weighted else "randomization_summary"
            summary = owner.loc[scope, basis, policy, method]
            col = (
                "reported_p_studentized"
                if weighted
                else ("reported_p_exact" if scope.startswith("nonattainment") else "reported_p_permutation")
            )
            check("S7 owner support", summary[["parents", "dual_parents", "n_entries"]], counts)
            check(
                "S7 owner inference",
                [summary.contrast_dual_minus_single, summary[col]],
                [contrast[i], pvals[i]],
                [2, 4],
            )
            if cis[i]:
                ci = (
                    ["contrast_studentized_low", "contrast_studentized_high"]
                    if weighted
                    else ["contrast_t_low", "contrast_t_high"]
                )
                check("S7 owner interval", summary[ci], cis[i], 2)
            if scope != "full_fleet_topology_clusters":
                check("S7 signed owner gain", summary.dual_gain - summary.single_gain, contrast[i], 2)
                if scope == "full_fleet" and basis == net and not weighted and i == 0:
                    check(
                        "S7 equal-owner means", [summary.dual_gain, summary.single_gain], [-35.46, -1.62], 2
                    )
            if scope == "full_fleet" and basis == net and weighted:
                check("S7 unstudentized sensitivity", summary.reported_p_permutation, [0.0464, 0.7044][i], 4)
    paired = owner.xs(
        ("nonattainment_within_owner", net, "paired_contrast"), level=("scope", "aux_scaling", "row_type")
    )
    for policy, values in [("$5,000/ton", [-38.05, 6.98, -45.04]), (MINIMUM, [23.63, 7.73, 15.90])]:
        row = paired.loc[policy]
        check(
            "S7 within-owner entries",
            row[["dual_entries", "single_entries", "n_entries"]],
            [1274, 1838, 3112],
        )
        check(
            "S7 within-owner difference",
            [row.dual_gain, row.single_gain, row.dual_gain - row.single_gain],
            values,
            2,
        )
    check("3b pooled overlap entries", total, 189317)
