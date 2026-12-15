"""Tests for steady/dispatch operators, QR orthogonality, and owner-level permutation inference."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import expit

from ccgt_dispatch.equiv_grey_net import (
    EquivGreyBlockModel,
    dual_thermal_decay,
    max_qr_orthogonality,
    parent_balanced_weight,
    project_monotone_convex_steady,
    sibling_state_representation,
    soft_nonnegative,
    softplus_hinge,
    twin_swap_check,
    weighted_qr_orthogonal_project,
    willans_steady_basis,
)
from ccgt_dispatch.dispatch import (
    discrete_gcm_envelope,
    evaluate_zero_import_parity,
    net_replacement_energy,
    select_optimal_menu_policy,
    shadow_price_objective,
)
from ccgt_dispatch.io import matched_forecasts
from ccgt_dispatch.tmle_inference import (
    _small_roster_draws,
    bounded_logistic_tmle_step,
    classify_six_action_trajectory,
    equal_owner_permutation_test,
    exact_enumerated_permutation_test,
    kish_studentized_permutation_test,
    positivity_overlap_mask,
)
from ccgt_dispatch.io import load_owner_inference_inputs, load_qr_diagnostics


def test_steady_components():
    r = np.array([-3.0, 0.0, 2.0])
    assert_allclose(soft_nonnegative(r), (r + np.sqrt(r * r + 1e-6)) / 2)
    assert soft_nonnegative(-1e8) > 0
    assert softplus_hinge(0.48, 0.48) == pytest.approx(0.025 * np.log(2))
    assert np.isfinite(softplus_hinge(1000.0, 0.48))
    x = np.linspace(0.3, 1.05, 70)
    inactive = willans_steady_basis(x, False)
    active = willans_steady_basis(x, True)
    assert_allclose(active[:, :4], inactive[:, :4])
    assert_array_equal(inactive[:, 4], np.zeros(len(x)))
    assert_allclose(active[:, 4], softplus_hinge(x, 0.95))
    assert_allclose(dual_thermal_decay(8), np.exp(-8 / np.array([8, 36])))
    assert_allclose(dual_thermal_decay(0), [1, 1])
    assert_allclose(parent_balanced_weight([0, 1, 24]), [0, 0.04, 0.5])


@pytest.mark.parametrize("redundant", [False, True])
def test_weighted_projection(redundant):
    rng = np.random.default_rng(9)
    j = rng.normal(size=(63, 5))
    if redundant:
        j[:, 3] = 2 * j[:, 1]
    w = rng.uniform(0.2, 3, len(j))
    w[0] = 0
    z = rng.normal(size=(len(j), 4))
    projected = weighted_qr_orthogonal_project(j, z, w)
    assert np.max(np.abs(j.T @ (w[:, None] * projected))) < 1e-12
    assert_allclose(projected[0], z[0])
    assert_allclose(weighted_qr_orthogonal_project(j, projected, w), projected, atol=2e-14)
    assert_allclose(weighted_qr_orthogonal_project(j, z[:, 2], w), projected[:, 2], atol=1e-14)


def test_metric_projection():
    knots = (0.48, 0.74, 0.95)
    u = np.linspace(0.3, 1.05, 300)
    gram = np.eye(5)
    gram[0, 2] = gram[2, 0] = 0.5
    raw = np.array([4.0, 2.0, -1.0, 1.0, 1.0])
    projected = project_monotone_convex_steady(raw, gram, knots, u)
    assert_allclose(projected, [3.5, 2.0, 0.0, 1.0, 1.0], atol=1e-12)
    raw = np.array([1.0, -1.0, 0.3, -0.6, 1.0])
    b = project_monotone_convex_steady(raw, gram, knots, u)
    assert np.all(b[2:] >= 0)
    for fired in (False, True):
        slopes = expit((u[:, None] - knots) / 0.025)
        slopes[:, -1] *= fired
        assert np.all(b[1] + slopes @ b[2:] > 0)
        assert np.all((slopes * (1 - slopes)) @ b[2:] >= 0)
    assert_allclose(project_monotone_convex_steady(projected, gram, knots, u), projected)
    reversed_b = project_monotone_convex_steady(raw, gram, knots, u[::-1])
    assert_allclose(reversed_b, b, atol=1e-12)


def test_exchange_of_entire_headers():
    u = np.array([[0.3, 0.95], [0.74, 0.62], [0.21, 0]])
    k = np.array([[1, 2], [2, 1], [1, 0]])
    n = np.array([2, 3])
    duct = [False, True]
    model = EquivGreyBlockModel(
        beta=(0.5, 1.8, 0.35, 0.6, 0.25),
        sibling_beta=(0.04, 0.025, 0.01),
    )
    sib = sibling_state_representation(k, n, u)
    assert_allclose(sib[..., 0], k / n)
    assert_array_equal(sib[..., 2], k > 0)
    assert twin_swap_check(model, k, n, u, duct) == 0
    out = model.predict_twin_blocks(k, n, u, duct)
    assert out[-1, 1] == 0
    out_offline_nan = model.predict_twin_blocks([2, 0], [2, 2], [0.8, np.nan], [False, False])
    assert np.isfinite(out_offline_nan[0]) and out_offline_nan[1] == 0.0
    assert_allclose(out[:, 0], model.predict_steady(u[:, 0], False, sib[:, 1, :]))
    sweep = model.predict_steady(np.linspace(0.3, 1.05, 100), False, [0.5, 0.6, 1.0])
    assert np.all(np.diff(sweep) > 0) and np.all(np.diff(sweep, n=2) >= 0)


def test_convex_minorant_on_irregular_knots():
    x = np.array([0.0, 0.1, 0.4, 0.8, 1.0])
    y = np.array([0.0, 0.5, 0.2, 0.9, 1.0])
    hull = discrete_gcm_envelope(x, y)
    assert_allclose(hull, [0, 0.05, 0.2, 0.2 + 0.8 * 2 / 3, 1])
    assert np.all(hull <= y)
    assert np.all(np.diff(np.diff(hull) / np.diff(x)) >= -1e-14)
    assert_allclose(discrete_gcm_envelope(x, x * x), x * x)
    with pytest.raises(ValueError):
        discrete_gcm_envelope([0, 1, 1], [0, 1, 2])
    with pytest.raises(ValueError):
        discrete_gcm_envelope([0.0, 0.5, 1.0], [0.0, np.nan, 2.0])


def test_menu_and_units():
    menu = pd.DataFrame(
        dict(heat_mmbtu=[10, 20, 15], net_system_afternoon_nox_lb=[25.0, 1.0, 1.0]),
        index=["low fuel", "higher fuel", "lower fuel"],
    )
    assert select_optimal_menu_policy(menu).name == "low fuel"
    assert select_optimal_menu_policy(menu, 5000).name == "lower fuel"
    assert select_optimal_menu_policy(menu, lexicographic_min_nox=True).name == "lower fuel"
    assert shadow_price_objective(3.0, -2.0, 5000) == 8.5
    assert_allclose(net_replacement_energy([-100, 0, 100]), [97.11282768, 0, -97.11282768])
    bad_menu = pd.DataFrame(dict(heat_mmbtu=[10.0, np.nan], net_system_afternoon_nox_lb=[1.0, 2.0]))
    with pytest.raises(ValueError):
        select_optimal_menu_policy(bad_menu, 5000)


def test_zero_import_window_pairs():
    rows = pd.DataFrame(
        dict(
            window=[1, 2, 1, 2],
            topology_group=["dual", "single"] * 2,
            boundary="same_plant_internal",
            policy=["Fuel-Min"] * 2 + ["min_afternoon_nox"] * 2,
            schedule_sha256=["a", "b", "c", "b"],
            imported_gross_mwh=0.0,
            grid_replacement_afternoon_nox_lb=0.0,
            co2_ton=[12, 8, 15, 8],
            net_system_afternoon_nox_lb=[13, 11, 5, 11],
        )
    )
    summary = evaluate_zero_import_parity(rows)
    assert_allclose(summary.changed_share, [1, 0])
    assert_allclose(summary.delta_nox_lb, [-8, 0])
    with pytest.raises(ValueError):
        evaluate_zero_import_parity(rows.iloc[:-1])
    with pytest.raises(ValueError):
        evaluate_zero_import_parity(rows.assign(imported_gross_mwh=0.1))
    with pytest.raises(ValueError):
        evaluate_zero_import_parity(rows.assign(imported_gross_mwh=np.nan))
    dup_summary = pd.DataFrame(
        dict(
            boundary=["same_plant_internal"] * 4,
            policy=["Fuel-Min", "Fuel-Min", "min_afternoon_nox", "min_afternoon_nox"],
            topology_group=["dual_block", "dual_block", "dual_block", "dual_block"],
            windows=[10, 10, 10, 10],
            changed_windows=[0, 0, 5, 5],
            imported_gross_mwh=[0.0] * 4,
            grid_replacement_afternoon_nox_lb=[0.0] * 4,
            co2_ton=[100.0] * 4,
            net_system_afternoon_nox_lb=[50.0, 50.0, 40.0, 40.0],
        )
    )
    with pytest.raises(ValueError):
        evaluate_zero_import_parity(dup_summary)


@pytest.mark.parametrize(
    "k,opening,dual,consolidated,split,action",
    [
        ([4, 2, 0], 4, True, 2, 0, 4),
        ([2, 2, 3], 2, True, 3, 0, 0),
        ([3, 2, 2], 3, True, 2, 0, 2),
        ([3, 2, 2], 3, True, 0, 2, 3),
        ([3, 2, 1], 3, True, 0, 0, 1),
        ([2, 1], 2, False, 0, 0, 1),
        ([4, 2, 2], 4, True, 1, 1, 5),
        ([3, 2], 3, True, 1, 0, 5),
    ],
)
def test_action_precedence(k, opening, dual, consolidated, split, action):
    assert classify_six_action_trajectory(k, opening, dual, consolidated, split) == action


def test_inference_input_guards():
    assert classify_six_action_trajectory([2.0, np.nan], 2, False, 0, 0) == -1
    with pytest.raises(ValueError):
        dual_thermal_decay([0.0, np.nan])
    with pytest.raises(ValueError):
        exact_enumerated_permutation_test([1.0, 2.0, 3.0, np.nan], [True, True, False, False])
    with pytest.raises(ValueError):
        exact_enumerated_permutation_test([1.0, 2.0, 3.0], [True, True, True])
    with pytest.raises(ValueError):
        equal_owner_permutation_test([1.0, 2.0, 3.0, np.nan], [True, True, False, False], 100, 1)
    with pytest.raises(ValueError):
        kish_studentized_permutation_test(
            [1.0, 2.0, 3.0, np.nan], [1, 1, 1, 1], [True, True, False, False], n_perm=99, pooled_icc=0.01
        )
    with pytest.raises(ValueError):
        kish_studentized_permutation_test(
            [1.0, 2.0, 3.0, 4.0], [2.9, 2, 2, 2], [True, True, False, False], n_perm=99, pooled_icc=0.01
        )
    deg = kish_studentized_permutation_test(
        [1.0, 1.0, 0.0, 0.0], [2, 2, 2, 2], [True, True, False, False], n_perm=199, pooled_icc=0.01
    )
    assert not any(np.isnan(v) for v in deg["ci95"])
    cached = _small_roster_draws(8, 3, 25, 7)
    assert not cached.flags.writeable
    dup_fc = pd.DataFrame(
        dict(
            cohort=["c"] * 2,
            season_filter=["all"] * 2,
            adaptation_mode=["rolling_30_day"] * 2,
            scope=["full"] * 2,
            model_name=["m"] * 2,
            variant=["full"] * 2,
        )
    )
    with pytest.raises(ValueError):
        matched_forecasts(dup_fc)


def test_bounded_targeting_and_positivity():
    assert_array_equal(
        positivity_overlap_mask([0.049, 0.05, 0.95, 0.951, np.nan]), [False, True, True, False, False]
    )
    y = np.array([-2.0, 4.0, 1.0, np.nan])
    q = np.array([1.0, 1.5, 2.0, 1.7])
    match = np.array([True, True, True, False])
    g = np.array([0.2, 0.8, 0.5, 0.4])
    fitted, residual = bounded_logistic_tmle_step(y, q, match, g, -3.0, 7.0)
    assert np.all((fitted > -3) & (fitted < 7))
    score = np.average((y[match] - fitted[match]) / 10, weights=1 / g[match])
    assert abs(score) < 1e-12 and abs(score - residual) < 1e-15
    fitted, score = bounded_logistic_tmle_step(np.zeros(4), q, match, g, 0, 3)
    assert_array_equal(fitted, np.zeros(4))
    assert score == 0
    with pytest.raises(ValueError):
        bounded_logistic_tmle_step(y, q, ~np.ones(4, bool), g, -3.0, 7.0)


def test_anova_and_studentized_inference():
    samples = [[0, 2], [1, 1, 4], [5, 7], [5, 2, 5, 4], [3, 3, 3], [0, 1, 2]]
    n = np.array([len(x) for x in samples])
    g = np.array([np.mean(x) for x in samples])
    dual = np.array([True, True, False, False, False, False])
    flat = np.concatenate(samples)
    between = sum(n * (g - np.mean(flat)) ** 2) / (len(n) - 1)
    within = sum(sum((a - np.mean(a)) ** 2) for a in map(np.array, samples)) / (len(flat) - len(n))
    size = (sum(n) - sum(n * n) / sum(n)) / (len(n) - 1)
    rho = (between - within) / (between + (size - 1) * within)
    result = kish_studentized_permutation_test(flat, n, dual, n_perm=99, seed=41)
    assert result["pooled_icc"] == pytest.approx(rho)
    weights = n / (1 + (n - 1) * rho)

    def contrast(mask):
        means, variances = [], []
        for arm in (mask, ~mask):
            a = weights[arm] / weights[arm].sum()
            mean = a @ g[arm]
            q = sum(a * a)
            means.append(mean)
            variances.append(q / (1 - q) * sum(a * (g[arm] - mean) ** 2))
        return means[0] - means[1], np.sqrt(sum(variances))

    delta, se = contrast(dual)
    rng = np.random.default_rng(41)
    draws = []
    for _ in range(99):
        mask = np.zeros(len(g), bool)
        mask[rng.choice(len(g), 2, replace=False)] = True
        d, s = contrast(mask)
        draws.append(abs(d / s))
    assert_allclose(result["n_eff_dual"], sum(weights[dual]) ** 2 / sum(weights[dual] ** 2))
    assert_allclose([result["contrast"], result["se"], result["statistic"]], [delta, se, delta / se])
    assert result["p_stud"] == (1 + sum(np.array(draws) + 1e-12 >= abs(delta / se))) / 100
    assert_allclose(result["ci95"], delta + np.array([-1, 1]) * sorted(draws)[94] * se)
    with pytest.raises(ValueError, match="entry gains"):
        kish_studentized_permutation_test(g, n, dual)


def test_exact_label_enumeration():
    g = np.array([1.0, 2.0, 4.0, 7.0, 8.0])
    dual = np.array([True, True, False, False, False])
    result = exact_enumerated_permutation_test(g, dual)
    deltas = []
    for indices in combinations(range(len(g)), 2):
        mask = np.isin(np.arange(len(g)), indices)
        deltas.append(g[mask].mean() - g[~mask].mean())
    assert result["assignments"] == 10
    assert result["p_exact"] == np.mean(np.abs(deltas) >= abs(deltas[0]))


DATA = Path(__file__).resolve().parents[1] / "data"
QR_BATCHES = load_qr_diagnostics(DATA)
OWNER_INPUTS = load_owner_inference_inputs(DATA)


def test_diagnostic_rosters():
    assert len(QR_BATCHES) == 8
    assert max_qr_orthogonality(QR_BATCHES) < 1e-11
    assert len({(row["checkpoint"], row["head"]) for row in QR_BATCHES}) == 8
    assert {group: len(rows) for group, rows in OWNER_INPUTS.items()} == {
        "kish_owner_inference": 4,
        "precision_topology_clusters": 4,
        "nonattainment_exact_permutations": 8,
        "full_fleet_equal_owner": 4,
        "full_fleet_topology_clusters": 4,
    }


@pytest.mark.parametrize("row", QR_BATCHES, ids=lambda row: f"{row['checkpoint']}-{row['head']}")
def test_fitted_weighted_qr_orthogonality(row):
    jacobian = np.asarray(row["j_phys"])
    weights = np.asarray(row["weights"])
    residual_basis = np.asarray(row["residual_basis"])
    cross = np.einsum("ni,n,nj->ij", jacobian, weights, residual_basis)
    assert np.linalg.norm(cross, ord=np.inf) < 1e-11
    assert row["full_projection_inf_norm"] < 1e-12


def test_archived_plant10682_steady_sweep():
    sweep = pd.read_csv(DATA / "fig4_steady_sweep_plant10682.csv")
    load = sweep["load_fraction"].to_numpy()
    heat = sweep["heat_mmbtu_per_h"].to_numpy()
    unfired = sweep["unfired"].to_numpy()
    assert len(sweep) == 751
    assert_allclose(load, np.linspace(0.35, 1.10, 751), rtol=0, atol=1e-14)
    assert np.all(np.diff(heat) > 0)
    assert unfired.sum() >= 3
    assert np.all(np.diff(heat[unfired], 2) >= -1e-10)


def test_plant_disposition_roster():
    plants = pd.read_csv(DATA / "plant_disposition_203.csv")
    assert len(plants) == plants["plant_code"].nunique() == 203
    assert plants["parent_group_id"].nunique() == 138
    assert plants["split_role"].value_counts().to_dict() == {
        "seen_operators": 162,
        "unseen_operator_holdout": 41,
    }


def owner_case_id(row):
    return f"{row['scope']}-{row['policy']}-{row['aux_scaling']}"


@pytest.mark.parametrize(
    "row", OWNER_INPUTS["kish_owner_inference"] + OWNER_INPUTS["precision_topology_clusters"], ids=owner_case_id
)
def test_fitted_kish_owner_inference(row):
    result = kish_studentized_permutation_test(
        row["parent_deltas"],
        row["entry_counts"],
        row["group_is_dual"],
        row["permutation_draws"],
        row["permutation_seed"],
        pooled_icc=row["pooled_icc"],
    )
    assert result["p_stud"] == pytest.approx(row["reported_p_studentized"], abs=1e-12, rel=0)
    assert result["p_perm"] == pytest.approx(row["reported_p_permutation"], abs=1e-12, rel=0)
    assert result["contrast"] == pytest.approx(row["reported_diff"], abs=1e-10, rel=0)
    assert_allclose(result["ci95"], row["reported_studentized_ci"], atol=1e-10, rtol=0)


@pytest.mark.parametrize("row", OWNER_INPUTS["nonattainment_exact_permutations"], ids=owner_case_id)
def test_fitted_nonattainment_exact_permutations(row):
    assert row["scope"] in {"nonattainment", "nonattainment_disjoint_parents"}
    result = exact_enumerated_permutation_test(row["parent_deltas"], row["group_is_dual"])
    assert result["assignments"] == row["exact_assignments"]
    assert result["p_exact"] == pytest.approx(row["reported_p_exact"], abs=1e-12, rel=0)
    assert result["contrast"] == pytest.approx(row["reported_diff"], abs=1e-10, rel=0)


@pytest.mark.parametrize(
    "row",
    OWNER_INPUTS["full_fleet_equal_owner"] + OWNER_INPUTS["full_fleet_topology_clusters"],
    ids=owner_case_id,
)
def test_fitted_fleet_seeded_permutations(row):
    result = equal_owner_permutation_test(
        row["parent_deltas"], row["group_is_dual"], row["permutation_draws"], row["permutation_seed"]
    )
    assert result["p_perm"] == pytest.approx(row["reported_p_permutation"], abs=1e-12, rel=0)
    assert result["contrast"] == pytest.approx(row["reported_diff"], abs=1e-10, rel=0)
