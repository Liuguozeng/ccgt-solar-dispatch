"""Trajectory labels, bounded targeting and owner-level randomization inference."""

from functools import lru_cache
from itertools import combinations, islice
from math import ceil, comb

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit


def classify_six_action_trajectory(k_series, k_open, dual_header, hours_consolidated, hours_split):
    """Classify a measured trajectory in the precedence order of Note S7.3."""
    k = np.asarray(k_series, float)
    if k.ndim != 1 or not k.size or not np.isfinite(k).all() or (k < 0).any():
        raise ValueError("Expected one complete sequence of online counts")
    if not np.all(k == np.floor(k)) or not np.isfinite(k_open) or k_open < 0:
        raise ValueError("Invalid turbine commitment")
    minimum = k.min()
    if minimum == 0:
        return 4
    if minimum >= k_open:
        return 0
    if dual_header and minimum == 2:
        if hours_consolidated >= 2 and hours_split == 0:
            return 2
        if hours_split >= 2 and hours_consolidated == 0:
            return 3
    if not dual_header or hours_split == hours_consolidated == 0:
        return 1
    return 5


def positivity_overlap_mask(propensities, low=0.05, high=0.95):
    """Elementwise support mask for the selected action probabilities."""
    if not 0 <= low <= high <= 1:
        raise ValueError("Invalid overlap interval")
    g = np.asarray(propensities)
    return (g >= low) & (g <= high)


def bounded_logistic_tmle_step(y, q_init, a_indicator, g_propensity, lower, upper):
    """Return targeted predictions and the signed, normalized IPW score.

    The score uses the dimensionless outcome after the affine transformation.
    Only outcomes on the observed policy action enter the intercept fit.
    """
    y, q, a, g = (np.asarray(v) for v in (y, q_init, a_indicator, g_propensity))
    if (
        not np.isfinite([lower, upper]).all()
        or upper <= lower
        or y.ndim != 1
        or not (y.shape == q.shape == a.shape == g.shape)
        or not np.isin(a, [0, 1]).all()
    ):
        raise ValueError("Invalid bounds or input shapes")
    a = a.astype(bool)
    if (
        not a.any()
        or not np.isfinite(q).all()
        or not np.isfinite(g).all()
        or np.any((g < 0) | (g > 1))
        or np.any(g[a] <= 0)
        or not np.isfinite(y[a]).all()
        or np.any((y[a] < lower) | (y[a] > upper))
    ):
        raise ValueError("The matched policy outcomes and propensities must identify a bounded mean")
    span = upper - lower
    truth = (y[a] - lower) / span
    offset = logit(np.clip((q - lower) / span, 1e-12, 1 - 1e-12))
    weights = 1.0 / g[a]
    weights /= weights.sum()
    if np.all(truth == 0) or np.all(truth == 1):
        return np.full(q.shape, lower if truth[0] == 0 else upper, dtype=float), 0.0

    def score(epsilon):
        return np.dot(weights, truth - expit(offset[a] + epsilon))

    epsilon = brentq(score, -750.0, 750.0, xtol=1e-14)
    return lower + span * expit(offset + epsilon), float(score(epsilon))


def _owner_data(gains, counts, is_dual):
    counts = np.asarray(counts)
    dual = np.asarray(is_dual)
    if (
        counts.ndim != 1
        or counts.shape != dual.shape
        or not np.isin(dual, [0, 1]).all()
        or not np.isfinite(counts).all()
        or (counts < 1).any()
        or (counts != np.floor(counts)).any()
    ):
        raise ValueError("Expected positive integer counts and one topology per owner")
    values = np.asarray(gains, float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Expected finite gains")
    return values, counts.astype(int), dual.astype(bool)


def _anova(gains, counts, rho_floor, pooled_icc):
    """Accept consecutive entry gains, or owner means with a supplied fitted ICC."""
    if pooled_icc is not None:
        if len(gains) != len(counts) or not rho_floor <= pooled_icc <= 0.99:
            raise ValueError("Precomputed ICC requires one gain per owner and a valid ICC")
        return gains, pooled_icc
    total, groups = counts.sum(), len(counts)
    if len(gains) != total or total <= groups:
        raise ValueError("Estimating ICC requires entry gains ordered by owner or a supplied pooled_icc")
    starts = np.r_[0, counts.cumsum()[:-1]]
    means = np.add.reduceat(gains, starts) / counts
    between = counts @ (means - gains.mean()) ** 2 / (groups - 1)
    within = np.sum((gains - np.repeat(means, counts)) ** 2) / (total - groups)
    n0 = (total - counts.astype(float) @ counts / total) / (groups - 1)
    denom = between + (n0 - 1) * within
    return means, np.clip((between - within) / denom if denom else 0.0, rho_floor, 0.99)


def _moments(mask, weights, gains):
    a = mask * weights
    a /= a.sum(axis=1, keepdims=True)
    mean = np.sum(a * gains, axis=1)
    q = np.sum(a * a, axis=1)
    variance = q / (1 - q) * np.sum(a * (gains - mean[:, None]) ** 2, axis=1)
    return mean, variance, 1 / q


def _studentized(mask, weights, gains):
    dual, vd, nd = _moments(mask, weights, gains)
    single, vs, ns = _moments(~mask, weights, gains)
    delta = dual - single
    se = np.sqrt(vd + vs)
    zero_se = np.where(delta == 0, 0.0, np.copysign(np.inf, delta))
    return delta, se, np.divide(delta, se, out=zero_se, where=se > 0), nd, ns


def _draw_indices(rng, owners, dual_count, draws):
    indices = np.empty((draws, dual_count), dtype=np.intp)
    for row in indices:
        row[:] = rng.choice(owners, dual_count, replace=False)
    return indices


@lru_cache(maxsize=2)
def _small_roster_draws(owners, dual_count, draws, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    return _draw_indices(rng, owners, dual_count, draws)


def _assignment_batches(owners, dual_count, draws, seed):
    """Reuse identical owner permutations across policies on the same roster."""
    rng = np.random.Generator(np.random.PCG64(seed))
    saved = None
    if dual_count * draws <= 500_000:
        saved = _small_roster_draws(owners, dual_count, draws, seed)
    for start in range(0, draws, 512):
        n = min(512, draws - start)
        selected = (
            saved[start : start + n] if saved is not None else _draw_indices(rng, owners, dual_count, n)
        )
        mask = np.zeros((n, owners), dtype=bool)
        mask[np.arange(n)[:, None], selected] = True
        yield start, mask


def kish_studentized_permutation_test(
    gains, counts, is_dual, n_perm=20000, seed=202608, rho_floor=0.01, *, pooled_icc=None
):
    """Permute owner topology with gain and entry count kept together.

    Supply individual gains in contiguous owner order to estimate the ANOVA
    ICC. For archived owner means, pass the independently fitted pooled ICC.
    """
    gains, counts, dual = _owner_data(gains, counts, is_dual)
    if min(dual.sum(), (~dual).sum()) < 2 or n_perm < 19 or not 0 <= rho_floor <= 0.99:
        raise ValueError("Studentization needs two owners per arm and at least 19 draws")
    means, rho = _anova(gains, counts, rho_floor, pooled_icc)
    weights = counts / (1 + (counts - 1) * rho)
    centered = means - means.mean()
    d, se, t, nd, ns = (x.item() for x in _studentized(dual[None, :], weights, centered))
    draws = np.empty(n_perm)
    unscaled_tail = 0
    tolerance = 64 * np.finfo(float).eps * np.max(np.abs(centered))
    for start, mask in _assignment_batches(len(dual), int(dual.sum()), n_perm, seed):
        count = len(mask)
        delta, _, score, _, _ = _studentized(mask, weights, centered)
        unscaled_tail += np.count_nonzero(np.abs(delta) + tolerance >= abs(d))
        draws[start : start + count] = np.abs(score)
    rank = ceil(0.95 * (n_perm + 1)) - 1
    critical = np.partition(draws, rank)[rank]
    return dict(
        contrast=d,
        se=se,
        statistic=t,
        pooled_icc=float(rho),
        n_eff_dual=nd,
        n_eff_single=ns,
        p_stud=(1 + np.count_nonzero(draws + 1e-12 >= abs(t))) / (1 + n_perm),
        p_perm=(1 + unscaled_tail) / (1 + n_perm),
        ci95=(d - critical * se, d + critical * se),
    )


def _equal_owner_groups(gains, is_dual):
    g = np.asarray(gains, np.longdouble)
    dual = np.asarray(is_dual)
    if (
        g.ndim != 1
        or g.shape != dual.shape
        or not np.isfinite(g).all()
        or not np.isin(dual, [0, 1]).all()
        or not 0 < dual.sum() < len(g)
    ):
        raise ValueError("Both groups must contain finite owner gains")
    dual = dual.astype(bool)
    return g, dual


def equal_owner_permutation_test(gains, is_dual, n_perm, seed):
    """Two-sided randomization test with fixed topology counts and a sampled null."""
    g, dual = _equal_owner_groups(gains, is_dual)
    if n_perm < 1:
        raise ValueError("Expected at least one assignment")
    g = g - g.mean()
    delta = g[dual].mean() - g[~dual].mean()
    k = int(dual.sum())
    tolerance = (8 + k) * np.finfo(g.dtype).eps * max(np.abs(g).max(), abs(delta))
    total = g.sum()
    extreme = 0
    for _, mask in _assignment_batches(len(g), k, n_perm, seed):
        selected = (mask * g).sum(axis=1)
        contrasts = selected / k - (total - selected) / (len(g) - k)
        extreme += np.count_nonzero(np.abs(contrasts) + tolerance >= abs(delta))
    return dict(contrast=float(delta), p_perm=(1 + extreme) / (1 + n_perm))


def exact_enumerated_permutation_test(gains, is_dual):
    """Two-sided equal-owner mean contrast over all fixed-size label assignments."""
    g, dual = _equal_owner_groups(gains, is_dual)
    d = g[dual].mean() - g[~dual].mean()
    g = g - g.mean()
    k = min(dual.sum(), (~dual).sum())
    assignments = comb(len(g), k)
    tolerance = (8 + k) * np.finfo(g.dtype).eps * max(np.abs(g).max(), abs(d))
    total = g.sum()
    # Limit memory independently of the number of possible partitions.
    partitions = combinations(range(len(g)), k)
    extreme = 0
    while chunk := list(islice(partitions, 2048)):
        subtotals = g[np.asarray(chunk)].sum(axis=1)
        contrasts = subtotals / k - (total - subtotals) / (len(g) - k)
        extreme += np.count_nonzero(np.abs(contrasts) + tolerance >= abs(d))
    return dict(contrast=float(d), assignments=assignments, p_exact=extreme / assignments)
