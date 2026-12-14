"""Regression checks on the exported manuscript and supplementary tables."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ccgt_dispatch.tables import GRID, MINIMUM, MODEL, NET, OUTCOMES, STACK, WARM, export_tables


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    data = Path(__file__).resolve().parents[1] / "data"
    paths = export_tables(data, tmp_path_factory.mktemp("tables"))
    return {number: pd.read_csv(path) for number, path in paths.items()}


def panel(frame, name, *keys):
    return frame[frame.panel.eq(name)].pivot(index=list(keys), columns="measure", values="value")


def test_complete_exports(tables):
    # Long-format tables only populate identifier columns relevant to each panel.
    sizes = {
        "1": 73, "2": 415, "3a": 1920, "3b": 60,
        "S1": 216, "S2": 24, "S3": 112, "S4": 16, "S5": 64, "S5b": 192, "S6": 256, "S7": 924,
    }
    assert tables.keys() == sizes.keys()
    panels = {
        "1": {"Matched plants", "Cold starts", "Matched episodes"},
        "2": {"Trajectory error", "Rolling owner comparisons", "Shutdown regret", "Seen owners, pooled"},
        "S1": {"Matched plants", "Extended period"},
        "S5": {"Candidate dispositions", "Delivered service"},
        "S7": {"Policy contrasts", "Owner inference"},
    }
    forecast_key = ["cohort", "season_filter", "variant", "model_name"]
    keys = {
        "3a": ["regime_slice", "boundary", "stratum", "topology_group", "policy"],
        "3b": ["period", "scope", "policy"],
        "S2": ["comparison", "cooling_band"],
        "S3": forecast_key, "S4": forecast_key,
        "S5b": ["period", "regime_slice", "topology_group", "policy"],
        "S6": ["optimizer", "scoring_model", "policy"],
    }
    for number, frame in tables.items():
        assert len(frame) == sizes[number], number
        if number in panels:
            assert set(frame.panel) == panels[number]
            assert frame.measure.notna().all() and np.isfinite(frame.value).all()
            assert not frame.drop(columns="value").duplicated().any()
        else:
            ids = frame[keys[number]]
            assert ids.notna().all().all() and not ids.duplicated().any()
            values = frame.select_dtypes("number").drop(
                columns=[
                    "dual_to_single_changed_share_ratio",
                    "marginal_co2_t_per_lb_nox",
                    "share_2026_pct",
                    "delta_stack_nox_pct",
                    "delta_net_nox_pct",
                    "delta_net_nox_lb_per_changed_window",
                    "avg_fuel_abatement_usd_per_short_ton",
                ],
                errors="ignore",
            )
            assert np.isfinite(values).all().all()


def test_paired_plants_and_starts(tables):
    matched = panel(tables["S1"], "Matched plants", "interior_dwell_h", "mode")
    paired = matched.loc[4, "hardware_balanced_half_sum"]
    assert (paired.cells, paired.plants, paired.plants_with_heat_penalty) == (55, 8, 7)
    heat = "split_minus_mode_heat_rate_mmbtu_per_mwh"
    assert paired[heat] == pytest.approx(0.1722, abs=0.00005)
    assert 0 < paired[heat + "_ci_low"] < paired[heat] < paired[heat + "_ci_high"]

    cold = tables["S2"].set_index(["comparison", "cooling_band"]).xs("73+", level="cooling_band")
    assert cold.loc["within_block_1_to_2", "median_within_delta_nox_lb"] == pytest.approx(41.11, abs=0.005)
    assert cold.loc["cross_block_0_to_1", "median_within_delta_heat_mmbtu"] == pytest.approx(-7.18, abs=0.005)
    episodes = panel(tables["1"], "Matched episodes", "sample")
    assert episodes.loc["All matched pairs", "pairs"] == 555
    hist = episodes.loc["Historical 6–8 h"]
    assert (hist.co2_savings_nox_penalty, hist.pairs) == (145, 205)
    assert hist.median_delta_co2_metric_ton == pytest.approx(-61.75, abs=0.005)
    assert hist.median_delta_nox_lb == pytest.approx(46.58, abs=0.005)


def test_unseen_utility_forecasts(tables):
    winners = panel(tables["2"], "Rolling owner comparisons", "year", "season_filter", "outcome", "comparison")
    comparison = winners.loc[2025, "may_sep", OUTCOMES[0], "config_graph_spline"]
    assert (comparison.lower_rmse, comparison.parents) == (16, 20)
    assert comparison.signed_rank_p == pytest.approx(0.0094, abs=0.00005)
    keys = ["cohort", "season_filter", "variant", "model_name"]
    forecasts = tables["S3"].set_index(keys)
    rolling = ("2025 unseen", "all", "rolling_30_day", MODEL)
    assert forecasts.loc[rolling, OUTCOMES].to_numpy() == pytest.approx([5.33, 30.28], abs=0.005)
    coverage = tables["S4"].set_index(keys).loc["2025 unseen", "may_sep", "rolling_30_day", MODEL]
    assert coverage.tasks == 3888 and coverage.parents == 20
    assert coverage.parent_weighted_joint_coverage_pct == pytest.approx(99.2, abs=0.05)
    assert coverage.median_nox_full_width_kg == pytest.approx(0.45359237 * coverage.median_nox_full_width_lb)


def test_screening_conserves_candidate_windows(tables):
    dispositions = panel(tables["S5"], "Candidate dispositions", "regime_slice")
    counts = dispositions.drop(columns="settled_candidates")
    assert (counts >= 0).all().all()
    assert counts.sum(axis=1).eq(dispositions.settled_candidates).all()
    assert dispositions.settled_candidates.eq(145_676).all()
    assert counts.loc["strict_self_reserve_continuity", "accepted"] == 2_537
    assert counts.loc["full_market_fleet", "accepted"] == 29_441


@pytest.mark.parametrize("number,prefix", [("3a", "delta_"), ("3b", "abatement_gain_")])
def test_stack_and_grid_accounting(tables, number, prefix):
    frame = tables[number]
    for tag in ("", prefix):
        components = frame[tag + STACK] + frame[tag + GRID]
        assert components.to_numpy() == pytest.approx(frame[tag + NET].to_numpy(), rel=0, abs=2e-8)


def test_zero_import_flexibility(tables):
    fleet = tables["3a"].query("regime_slice == 'full_market_fleet' and policy == @MINIMUM")
    warm = fleet[fleet.stratum.eq(WARM)]
    internal = warm[warm.boundary.eq("same_plant_internal")].set_index("topology_group")
    dual, single = internal.loc["dual_block"], internal.loc["single_block"]
    shares = [100 * row.changed_windows / row.windows for row in (dual, single)]
    assert shares == pytest.approx([87.4, 21.1], abs=0.05)
    ratio = internal.loc["all", "dual_to_single_changed_share_ratio"]
    assert ratio == pytest.approx(shares[0] / shares[1])
    assert ratio == pytest.approx(4.15, abs=0.005)
    all_windows = fleet.query("topology_group == 'all' and stratum == 'all'").set_index("boundary")
    marginal = all_windows.loc["ba_cems_marginal"]
    assert marginal["delta_" + NET] == pytest.approx(-468_135, abs=0.5)


def test_high_solar_curtailment(tables):
    fleet = tables["3a"].query(
        "regime_slice == 'full_market_fleet' and boundary == 'high_solar_curtailment' "
        "and stratum == 'all' and topology_group == 'all'"
    ).set_index("policy")
    priced = fleet.loc[["$15,000/ton", "$40,000/ton"]]
    assert priced["delta_" + STACK].to_numpy() == pytest.approx([-34_745.6, -70_179.8], abs=0.05)
    assert priced["delta_" + NET].to_numpy() == pytest.approx([-157_942.2, -308_614.0], abs=0.05)


def test_shared_menu_replay(tables):
    replay = tables["S6"]
    assert replay.windows.eq(2537).all() and replay.mean_regret.ge(0).all()
    assert set(replay.loc[replay.policy.eq(MINIMUM), "regret_unit"]) == {"lb NOx/window"}
    assert set(replay.loc[replay.policy.ne(MINIMUM), "regret_unit"]) == {"USD/window"}
    priced = replay[replay.policy.eq("$5,000/ton")].pivot(
        index="optimizer", columns="scoring_model", values="mean_regret"
    )
    grey = priced.loc["EquivGrey-Net Epigraph MILP"]
    assert grey["EquivGrey-Net"] == pytest.approx(0)
    physics = ["ConfigGraph-Spline", "ISO MSG-UC"]
    assert grey[physics].to_numpy() == pytest.approx([402.85, 536.57], abs=0.005)
    ratios = priced.loc["Matched-Menu CatBoost", physics] / grey[physics]
    assert ratios.to_numpy() == pytest.approx([2.89, 2.29], abs=0.005)
    assert priced.loc["EquivGrey-Net Full-Replay MILP"].to_numpy() == pytest.approx(grey.to_numpy())


def test_policy_changes_and_owner_gains(tables):
    policy = tables["3b"].set_index(["period", "scope", "policy"])
    hold = policy.loc[2025, "all", "Always Hold"]
    for col in (STACK, GRID, NET):
        baseline = policy.xs("Reported", level="policy")[col]
        expected = baseline.reindex(policy.index.droplevel("policy")).to_numpy() - policy[col].to_numpy()
        assert policy["abatement_gain_" + col].to_numpy() == pytest.approx(expected, abs=1e-10)
    assert hold["abatement_gain_" + NET] == pytest.approx(34.23, abs=0.005)
    assert hold["abatement_gain_" + STACK] < 0 < hold["abatement_gain_" + GRID]
    assert [hold.delta_ci_low, hold.delta_ci_high] == pytest.approx([23.67, 44.62], abs=0.005)
    assert hold.extra_onsite_co2_metric_ton == pytest.approx(329.0, abs=0.05)

    contrasts = panel(tables["S7"], "Policy contrasts", "period", "scope", "policy")
    pd.testing.assert_frame_equal(
        contrasts,
        policy,
        check_like=True,
        check_dtype=False,
        check_names=False,
        check_index_type=False,
    )

    # S7 expresses owner gains as reported minus policy (lb per entry).
    owners = panel(tables["S7"], "Owner inference", "scope", "aux_scaling", "policy", "row_type")
    row = owners.loc["full_fleet", "net_gross_aligned", MINIMUM, "precision_randomization_summary"]
    assert (row.parents, row.dual_parents) == (73, 13)
    assert row.dual_gain - row.single_gain == pytest.approx(row.contrast_dual_minus_single)
    assert row.contrast_dual_minus_single == pytest.approx(-6.43, abs=0.005)
    assert row.contrast_studentized_low < 0 < row.contrast_studentized_high
    assert row.reported_p_studentized == pytest.approx(0.6621, abs=0.00005)


def test_zero_import_four_regime_table_s5b(tables):
    s5b = tables["S5b"].set_index(["period", "regime_slice", "topology_group", "policy"])
    full_dual = s5b.loc[("all_2025_2026q3", "full_market_fleet", "dual_block", MINIMUM)]
    full_sgl = s5b.loc[("all_2025_2026q3", "full_market_fleet", "single_block", MINIMUM)]
    assert full_dual.feasibility_pct == pytest.approx(100 * 103 / 717, abs=1e-6)
    assert full_dual.share_2026_pct == pytest.approx(100 * 99 / 103, abs=1e-6)
    assert full_dual.changed_share_pct == pytest.approx(100 * 90 / 103, abs=1e-6)
    assert full_sgl.changed_share_pct == pytest.approx(100 * 12 / 57, abs=1e-6)
    assert full_dual.abatement_lb_per_gwh == pytest.approx(1.28, abs=0.01)
    assert full_sgl.abatement_lb_per_gwh == pytest.approx(0.72, abs=0.01)
    assert full_dual.marginal_co2_t_per_lb_nox == pytest.approx(1.166, abs=0.002)
    assert full_sgl.marginal_co2_t_per_lb_nox == pytest.approx(0.778, abs=0.002)
    # Strict self-reserve $15k/ton Simpson period-weight reversal
    sr15_25 = s5b.loc[("2025", "strict_self_reserve_continuity", "dual_block", "$15,000/ton")]
    sr15_26 = s5b.loc[("2026Q1-Q3", "strict_self_reserve_continuity", "dual_block", "$15,000/ton")]
    sr15_all = s5b.loc[("all_2025_2026q3", "strict_self_reserve_continuity", "dual_block", "$15,000/ton")]
    assert sr15_25.marginal_co2_t_per_lb_nox == pytest.approx(0.0268, abs=0.0005)
    assert sr15_26.marginal_co2_t_per_lb_nox == pytest.approx(0.0683, abs=0.0005)
    assert sr15_all.marginal_co2_t_per_lb_nox == pytest.approx(0.0679, abs=0.0005)
    # Period-stratified feasibility ratios and strictly negative dual-header parent-cluster CIs
    y25_d = s5b.loc[("2025", "full_market_fleet", "dual_block", MINIMUM)]
    y25_s = s5b.loc[("2025", "full_market_fleet", "single_block", MINIMUM)]
    y26_d = s5b.loc[("2026Q1-Q3", "full_market_fleet", "dual_block", MINIMUM)]
    y26_s = s5b.loc[("2026Q1-Q3", "full_market_fleet", "single_block", MINIMUM)]
    assert y25_d.feasibility_pct / y25_s.feasibility_pct == pytest.approx(4.73, abs=0.05)
    assert y26_d.feasibility_pct / y26_s.feasibility_pct == pytest.approx(12.31, abs=0.05)
    d15 = s5b.loc[("all_2025_2026q3", "full_market_fleet", "dual_block", "$15,000/ton")]
    s15 = s5b.loc[("all_2025_2026q3", "full_market_fleet", "single_block", "$15,000/ton")]
    assert d15.parents == 4 and d15.mean_delta_system_nox_ci_high < 0
    assert s15.parents == 9 and s15.mean_delta_system_nox_ci_high == pytest.approx(0.0)


def test_fleet_paired_cis_and_abatement_economics(tables):
    lb_per_t = 2204.62262185
    t3a = tables["3a"].set_index(["regime_slice", "boundary", "stratum", "topology_group", "policy"])
    ba_15 = t3a.loc[("full_market_fleet", "ba_cems_marginal", "all", "all", "$15,000/ton")]
    ba_40 = t3a.loc[("full_market_fleet", "ba_cems_marginal", "all", "all", "$40,000/ton")]
    ba_mn = t3a.loc[("full_market_fleet", "ba_cems_marginal", "all", "all", MINIMUM)]
    assert ba_15.delta_net_nox_ci_low_lb / lb_per_t == pytest.approx(-77.1, abs=0.1)
    assert ba_15.delta_net_nox_ci_high_lb / lb_per_t == pytest.approx(-32.7, abs=0.1)
    assert ba_15.avg_fuel_abatement_usd_per_short_ton == pytest.approx(6043, abs=5)
    assert ba_40.delta_net_nox_ci_low_lb / lb_per_t == pytest.approx(-141.8, abs=0.1)
    assert ba_40.delta_net_nox_ci_high_lb / lb_per_t == pytest.approx(-65.3, abs=0.1)
    assert ba_40.avg_fuel_abatement_usd_per_short_ton == pytest.approx(15846, abs=5)
    assert ba_mn.avg_fuel_abatement_usd_per_short_ton > 600_000
    na_15 = t3a.loc[("full_market_fleet", "ba_cems_marginal", WARM, "all", "$15,000/ton")]
    na_40 = t3a.loc[("full_market_fleet", "ba_cems_marginal", WARM, "all", "$40,000/ton")]
    assert na_15.delta_stack_nox_pct == pytest.approx(-5.68, abs=0.05)
    assert na_40.delta_stack_nox_pct == pytest.approx(-11.15, abs=0.05)
    assert na_15.avg_fuel_abatement_usd_per_short_ton == pytest.approx(5769, abs=5)
    sc_15 = t3a.loc[("full_market_fleet", "high_solar_curtailment", "all", "all", "$15,000/ton")]
    sc_40 = t3a.loc[("full_market_fleet", "high_solar_curtailment", "all", "all", "$40,000/ton")]
    assert sc_15.delta_net_nox_ci_high_lb < 0 and sc_40.delta_net_nox_ci_high_lb < 0
    assert sc_15.avg_fuel_abatement_usd_per_short_ton == pytest.approx(6240, abs=5)
    dt_15 = t3a.loc[("forced_deep_trough_cycling", "ba_cems_marginal", "all", "dual_block", "$15,000/ton")]
    assert dt_15.delta_net_nox_ci_high_lb < 0
    assert dt_15.delta_co2_ci_low_ton < 0 < dt_15.delta_co2_ci_high_ton
