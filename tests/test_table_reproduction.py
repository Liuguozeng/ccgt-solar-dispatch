"""Scientific checks on the eleven tables produced by the public exporter."""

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
    # A long-format table may leave identifiers blank for panels that do not use them.
    sizes = {
        "1": 73, "2": 415, "3a": 1920, "3b": 60,
        "S1": 216, "S2": 24, "S3": 112, "S4": 16, "S5": 64, "S6": 256, "S7": 924,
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
            values = frame.select_dtypes("number").drop(columns="dual_to_single_changed_share_ratio", errors="ignore")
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


@pytest.mark.parametrize("number,prefix", [("3a", "delta_"), ("3b", "change_")])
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
    reported = policy.loc[2025, "all", "Reported"]
    assert hold["change_" + NET] == pytest.approx(hold[NET] - reported[NET])
    assert hold["change_" + NET] == pytest.approx(-34.23, abs=0.005)
    assert hold["change_" + STACK] > 0 and hold["change_" + GRID] < 0
    assert hold.delta_ci_low < hold["change_" + NET] < hold.delta_ci_high < 0

    # S7 expresses owner gains as reported minus policy (lb per entry).
    owners = panel(tables["S7"], "Owner inference", "scope", "aux_scaling", "policy", "row_type")
    row = owners.loc["full_fleet", "net_gross_aligned", MINIMUM, "precision_randomization_summary"]
    assert (row.parents, row.dual_parents) == (73, 13)
    assert row.dual_gain - row.single_gain == pytest.approx(row.contrast_dual_minus_single)
    assert row.contrast_dual_minus_single == pytest.approx(-6.43, abs=0.005)
    assert row.contrast_studentized_low < 0 < row.contrast_studentized_high
    assert row.reported_p_studentized == pytest.approx(0.6621, abs=0.00005)
