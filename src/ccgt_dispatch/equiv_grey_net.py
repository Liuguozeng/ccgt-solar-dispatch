"""Conditional steady rates for a pair of exchangeable steam headers."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.linalg import qr
from scipy.special import expit


def soft_nonnegative(r, eps=1e-6):
    """Smooth positive part, rationalized on the negative half-line."""
    r = np.asarray(r, dtype=float)
    root = np.hypot(r, np.sqrt(eps))
    return np.where(r < 0, (eps / (root + np.abs(r))) / 2, r / 2 + root / 2)


def softplus_hinge(u, knot, width=0.025):
    return width * np.logaddexp(0, (np.asarray(u) - knot) / width)


def willans_steady_basis(u, duct_fired, knot_low=0.48, knot_mid=0.74, knot_duct=0.95):
    """Intercept, load and three smooth hinges on the last axis."""
    u, fired = np.broadcast_arrays(np.asarray(u, float), duct_fired)
    return np.stack(
        (
            np.ones_like(u),
            u,
            softplus_hinge(u, knot_low),
            softplus_hinge(u, knot_mid),
            fired * softplus_hinge(u, knot_duct),
        ),
        axis=-1,
    )


def dual_thermal_decay(tau_off, tau_fast=8.0, tau_slow=36.0):
    """Remaining thermal stores after continuous offline dwell from a fully heated initial state."""
    hours = np.asarray(tau_off, float)
    if (
        not (np.all(np.isfinite(hours)) and np.isfinite(tau_fast) and np.isfinite(tau_slow))
        or np.any(hours < 0)
        or not 0 < tau_fast < tau_slow
    ):
        raise ValueError("Offline hours and time constants must be finite and nonnegative with 0 < tau_fast < tau_slow")
    return np.exp(-hours[..., None] / np.array([tau_fast, tau_slow]))


def parent_balanced_weight(n_parents, m0=24.0):
    n = np.asarray(n_parents, float)
    return n / (n + m0)


def sibling_state_representation(k_other, n_ct_other, u_other):
    """Fraction committed, normalized load and online indicator of the other header."""
    k, n, u = np.broadcast_arrays(k_other, n_ct_other, u_other)
    return np.stack((k / n, u, k > 0), axis=-1)


def weighted_qr_orthogonal_project(j_phys, z_raw, weights):
    """Remove the physical column space in the diagonal weighted inner product."""
    j, z, w = (np.asarray(x, float) for x in (j_phys, z_raw, weights))
    if j.ndim != 2 or j.shape[0] != len(z) or w.shape != (len(z),):
        raise ValueError("Jacobian, residuals and weights must align on axis 0")
    if np.any(w < 0) or not w.any():
        raise ValueError("Weights must be nonnegative and not all zero")
    active = w > 0
    scale = np.sqrt(w[active])[:, None]
    design = scale * j[active]
    q, r, _ = qr(design, mode="economic", pivoting=True)
    diag = np.abs(np.diag(r))
    rank = np.count_nonzero(diag > diag.max(initial=0) * max(design.shape) * np.finfo(float).eps)
    q = q[:, :rank]
    result = z.reshape(len(z), -1).copy()
    residual = scale * result[active]
    for _ in range(2):
        residual -= q @ (q.T @ residual)
    result[active] = residual / scale
    tol = 1e-12 * max(1.0, float(np.max(np.abs(j)) * np.max(w) * np.max(np.abs(result))))
    if np.max(np.abs(j.T @ (w[:, None] * result)), initial=0) >= tol:
        raise ArithmeticError("Weighted orthogonality residual exceeded tolerance")
    return result.reshape(z.shape)


def project_monotone_convex_steady(beta_raw, gram, knots, u_grid):
    """Gram-metric projection onto convex hinges and a positive left-end slope.

    There are four inequalities. Each active face reduces to an unconstrained
    quadratic solve. Because active hinges have nonnegative curvature, checking
    the unfired derivative at min(u_grid) suffices for monotonicity on the grid.
    """
    b, g, knots, u = (np.asarray(x, float) for x in (beta_raw, gram, knots, u_grid))
    if (
        b.shape != (5,)
        or g.shape != (5, 5)
        or knots.shape != (3,)
        or len(u) < 2
        or not all(np.all(np.isfinite(arr)) for arr in (b, g, knots, u))
    ):
        raise ValueError("Need finite 5 coefficients, 5x5 Gram matrix, 3 knots and >=2 grid points")
    if not np.allclose(g, g.T, rtol=1e-13, atol=1e-14):
        raise ValueError("Gram matrix must be symmetric")
    np.linalg.cholesky(g)
    slope = np.r_[0.0, 1.0, expit((u.min() - knots[:2]) / 0.025), 0.0]
    margin = 1e-8
    if np.all(b[2:] >= 0) and slope @ b >= margin:
        return b.copy()
    best, loss = None, np.inf
    for frozen in product((False, True), repeat=3):
        indices = [0, 1] + [i for i, zero in enumerate(frozen, 2) if not zero]
        for bind_slope in (False, True):
            offset = np.zeros(5)
            basis = np.eye(5)[:, indices]
            if bind_slope:
                offset[1] = margin
                basis = np.delete(basis, 1, axis=1)
                basis[1] = -(slope @ basis)
            coords = np.linalg.solve(basis.T @ g @ basis, basis.T @ g @ (b - offset))
            candidate = offset + basis @ coords
            if np.any(candidate[2:] < 0) or slope @ candidate < margin * (1 - 1e-5):
                continue
            delta = candidate - b
            value = delta @ g @ delta
            if value < loss:
                best, loss = candidate, value
    if best is None:
        raise ArithmeticError("No feasible steady projection")
    return best


@dataclass(frozen=True)
class EquivGreyBlockModel:
    """Shared steady-rate readout with monotone-convex Willans projection."""

    beta: tuple
    sibling_beta: tuple
    knots: tuple = (0.48, 0.74, 0.95)
    load_range: tuple = (0.0, 1.1)

    def __post_init__(self):
        projected = project_monotone_convex_steady(self.beta, np.eye(5), self.knots, self.load_range)
        object.__setattr__(self, "beta", tuple(projected))

    def predict_steady(self, u, duct_fired=False, sibling_state=None):
        rate = willans_steady_basis(u, duct_fired, *self.knots) @ self.beta
        if sibling_state is not None:
            rate = rate + np.asarray(sibling_state) @ self.sibling_beta
        return soft_nonnegative(rate)

    def predict_twin_blocks(self, k, n_ct, u, duct_fired=False):
        """Predict both blocks with the twin axis last, including offline zeros."""
        k, n, u, duct = np.broadcast_arrays(k, n_ct, u, duct_fired)
        if k.ndim == 0 or k.shape[-1] != 2:
            raise ValueError("Twin block arrays must have length 2 on the last axis")
        online = k > 0
        u_clean = np.where(online, np.asarray(u, float), 0.0)
        sibling = sibling_state_representation(k[..., ::-1], n[..., ::-1], u_clean[..., ::-1])
        return np.where(online, self.predict_steady(u_clean, duct, sibling), 0.0)


def twin_swap_check(model, k, n_ct, u, duct_fired=False):
    inputs = np.broadcast_arrays(k, n_ct, u, duct_fired)
    original = model.predict_twin_blocks(*inputs)
    swapped = model.predict_twin_blocks(*(x[..., ::-1] for x in inputs))
    return float(np.max(np.abs(original - swapped[..., ::-1])))


def max_qr_orthogonality(batches):
    """Largest infinity norm of J.T W Z across the fitted residual bases."""
    norms = []
    for batch in batches:
        weights = np.asarray(batch["weights"])
        weighted_basis = weights[:, None] * np.asarray(batch["residual_basis"])
        cross = np.einsum("ni,nj->ij", batch["j_phys"], weighted_basis)
        norms.append(np.linalg.norm(cross, ord=np.inf))
    return max(norms)
