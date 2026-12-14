"""Convex proposal curves, menu objectives and replacement-energy accounting."""

import numpy as np
import pandas as pd


def discrete_gcm_envelope(u_grid, y_values):
    """Return ordinates of the lower convex hull at the original load coordinates."""
    u, y = np.asarray(u_grid, float), np.asarray(y_values, float)
    if u.ndim != 1 or y.shape != u.shape or len(u) < 2 or (np.diff(u) <= 0).any():
        raise ValueError("u_grid must be 1D, strictly increasing, and aligned with y_values")
    hull = []
    for k in range(len(u)):
        while len(hull) >= 2:
            i, j = hull[-2:]
            if (y[j] - y[i]) * (u[k] - u[j]) < (y[k] - y[j]) * (u[j] - u[i]):
                break
            hull.pop()
        hull.append(k)
    return np.interp(u, u[hull], y[hull])


def net_replacement_energy(delta_g_gross, gamma_aux=0.9711282768):
    """Scale a signed gross generation difference to net MWh on the same basis.

    Passing a positive generation shortfall (-delta_g_gross > 0) returns
    positive grid replacement energy; passing a signed delta_g_gross preserves
    its sign. Default gamma_aux is the fleetwide EIA-923/CEMS net-to-gross
    auxiliary ratio.
    """
    return np.asarray(delta_g_gross, float) * gamma_aux


def shadow_price_objective(h_sys, n_aft_sys, price_usd_per_short_ton, gas_price=4.50):
    """System fuel (MMBtu) and afternoon NOx (lb) valued in USD."""
    return gas_price * np.asarray(h_sys) + price_usd_per_short_ton * np.asarray(n_aft_sys) / 2000.0


def select_optimal_menu_policy(menu_df, price_usd_per_short_ton=None, lexicographic_min_nox=False):
    """Select a feasible row from a single window, preserving row order on exact ties."""
    heat = menu_df.heat_mmbtu.to_numpy()
    nox = menu_df.net_system_afternoon_nox_lb.to_numpy()
    if len(heat) == 0:
        raise ValueError("Feasible schedule menu is empty")
    if lexicographic_min_nox:
        position = np.lexsort((heat, nox))[0]
    else:
        price = 0 if price_usd_per_short_ton is None else price_usd_per_short_ton
        position = np.argmin(shadow_price_objective(heat, nox, price))
    return menu_df.iloc[position]


def evaluate_zero_import_parity(df_windows):
    """Compare matched fuel-minimum and minimum-emission schedules by topology.

    Supply one stratum and regime. Both policies must serve the same windows
    with zero grid replacement energy.
    """
    subset = df_windows.loc[
        df_windows.boundary.eq("same_plant_internal")
        & df_windows.policy.isin(["Fuel-Min", "min_afternoon_nox"])
    ]
    if "windows" in subset:
        arms = subset[subset.topology_group.isin(["single_block", "dual_block"])]
        base = arms[arms.policy.eq("Fuel-Min")].set_index("topology_group").sort_index()
        alt = arms[arms.policy.eq("min_afternoon_nox")].set_index("topology_group").sort_index()
        if (
            len(base) != 2
            or not base.windows.equals(alt.windows)
            or (arms.imported_gross_mwh.abs() > 1e-9).any()
            or (arms.grid_replacement_afternoon_nox_lb.abs() > 1e-9).any()
        ):
            raise ValueError("Zero-import summary arms must match in window count with zero imports")
        return pd.DataFrame(
            dict(
                windows=alt.windows,
                changed_windows=alt.changed_windows,
                changed_share=alt.changed_windows / alt.windows,
                delta_co2_t=alt.co2_ton - base.co2_ton,
                delta_nox_lb=alt.net_system_afternoon_nox_lb - base.net_system_afternoon_nox_lb,
            )
        )
    keys = ["window", "topology_group"]
    if (
        subset.empty
        or subset.imported_gross_mwh.abs().max() > 1e-9
        or subset.grid_replacement_afternoon_nox_lb.abs().max() > 1e-9
    ):
        raise ValueError("Internal service boundary requires nonempty zero-import rows")

    def policy_rows(policy):
        return subset.loc[subset.policy.eq(policy)].set_index(keys).sort_index()

    base, alt = policy_rows("Fuel-Min"), policy_rows("min_afternoon_nox")
    if not base.index.equals(alt.index):
        raise ValueError("Fuel-Min and min_afternoon_nox must cover the same windows")
    rows = pd.DataFrame(
        {
            "changed": base.schedule_sha256.ne(alt.schedule_sha256),
            "delta_co2_t": alt.co2_ton - base.co2_ton,
            "delta_nox_lb": alt.net_system_afternoon_nox_lb - base.net_system_afternoon_nox_lb,
        }
    )
    summary = rows.groupby(level="topology_group").agg(
        windows=("changed", "size"),
        changed_windows=("changed", "sum"),
        delta_co2_t=("delta_co2_t", "sum"),
        delta_nox_lb=("delta_nox_lb", "sum"),
    )
    return summary.assign(changed_share=summary.changed_windows / summary.windows)
