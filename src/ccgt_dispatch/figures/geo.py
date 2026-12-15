"""Read Census boundaries and draw the contiguous-US map and regional insets."""

from __future__ import annotations

from pathlib import Path
import struct
import warnings
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle

from .style import (
    CHARCOAL,
    FJORD_ICE,
    FJORD_MID,
    MIST,
    OCHRE,
    ROSE,
    ROSE_BLUSH,
    SLATE_DARK,
    WHITE,
)

CONUS_EXCLUDE = {"02", "15", "60", "66", "69", "72", "78"}


def _albers_xy(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    phi1, phi2 = np.deg2rad(29.5), np.deg2rad(45.5)
    phi0, lam0 = np.deg2rad(37.5), np.deg2rad(-96.0)
    phi, lam = np.deg2rad(lat), np.deg2rad(lon)
    n = 0.5 * (np.sin(phi1) + np.sin(phi2))
    c = np.cos(phi1) ** 2 + 2.0 * n * np.sin(phi1)
    rho0 = np.sqrt(c - 2.0 * n * np.sin(phi0)) / n
    rho = np.sqrt(np.maximum(c - 2.0 * n * np.sin(phi), 1e-9)) / n
    theta = n * (lam - lam0)
    return rho * np.sin(theta), rho0 - rho * np.cos(theta)


def _read_census_zip(zip_path: Path) -> list[tuple[dict[str, str], list[np.ndarray]]]:
    with zipfile.ZipFile(zip_path) as zf:
        shp_name = next(n for n in zf.namelist() if n.endswith(".shp"))
        dbf_name = next(n for n in zf.namelist() if n.endswith(".dbf"))
        shp_bytes = zf.read(shp_name)
        dbf_bytes = zf.read(dbf_name)

    num_rec, hdr_len, rec_len = struct.unpack("<4xIHH20x", dbf_bytes[:32])
    fields = []
    pos = 32
    while pos < hdr_len - 1 and dbf_bytes[pos] != 0x0D:
        fname = dbf_bytes[pos : pos + 11].split(b"\x00", 1)[0].decode("latin1")
        flen = dbf_bytes[pos + 16]
        fields.append((fname, flen))
        pos += 32

    attrs_list = []
    offset = hdr_len
    for _ in range(num_rec):
        rec = dbf_bytes[offset + 1 : offset + rec_len]
        offset += rec_len
        d = {}
        cpos = 0
        for fname, flen in fields:
            d[fname] = rec[cpos : cpos + flen].decode("latin1", errors="ignore").strip()
            cpos += flen
        attrs_list.append(d)

    out = []
    p = 100
    idx = 0
    n_bytes = len(shp_bytes)
    while p < n_bytes and idx < len(attrs_list):
        _, content_words = struct.unpack(">2I", shp_bytes[p : p + 8])
        p += 8
        content = shp_bytes[p : p + content_words * 2]
        p += content_words * 2
        stype = struct.unpack("<I", content[:4])[0]
        rings: list[np.ndarray] = []
        if stype in (5, 15, 25):
            num_parts, num_pts = struct.unpack("<2I", content[36:44])
            parts = struct.unpack(f"<{num_parts}I", content[44 : 44 + 4 * num_parts])
            pts_raw = np.frombuffer(content, dtype="<f8", count=num_pts * 2, offset=44 + 4 * num_parts).reshape(
                num_pts, 2
            )
            bounds = list(parts) + [num_pts]
            for s_i, e_i in zip(bounds[:-1], bounds[1:]):
                seg = pts_raw[s_i:e_i]
                if len(seg) >= 3:
                    rings.append(seg)
        out.append((attrs_list[idx], rings))
        idx += 1
    return out


def draw_fleet_map(
    fig: plt.Figure, geo_dir: Path, counties_df: pd.DataFrame, blocks_df: pd.DataFrame
) -> None:
    status_map = dict(zip(counties_df["geoid_fips5"].str.zfill(5), counties_df["ozone_2015_status"]))
    county_shapes = _read_census_zip(geo_dir / "cb_2023_us_county_20m.zip")
    state_shapes = _read_census_zip(geo_dir / "cb_2023_us_state_20m.zip")

    ax_map = fig.add_axes([0.022, 0.599, 0.470, 0.280])
    ax_map.set_axis_off()

    c_polys, c_fcs, missing_counties = [], [], []
    for attr, rings in county_shapes:
        st = attr.get("STATEFP", "")
        if st in CONUS_EXCLUDE:
            continue
        geoid = attr.get("GEOID", "").zfill(5)
        if geoid not in status_map:
            missing_counties.append(geoid)
        st_oz = status_map.get(geoid, "attainment")
        fc = ROSE_BLUSH if st_oz == "nonattainment" else (FJORD_ICE if st_oz == "maintenance" else "#F6F8FA")
        for r in rings:
            px, py = _albers_xy(r[:, 0], r[:, 1])
            c_polys.append(np.column_stack([px, py]))
            c_fcs.append(fc)
    if missing_counties:
        warnings.warn(
            f"{len(missing_counties)} CONUS counties missing from ozone status table; defaulted to attainment",
            UserWarning,
            stacklevel=2,
        )

    s_polys = []
    for attr, rings in state_shapes:
        if attr.get("STATEFP", "") in CONUS_EXCLUDE:
            continue
        for r in rings:
            px, py = _albers_xy(r[:, 0], r[:, 1])
            s_polys.append(np.column_stack([px, py]))

    p_grp = blocks_df.groupby("plant_code", as_index=False).agg(
        lat=("lat", "first"),
        lon=("lon", "first"),
        na=("ozone_nonattainment", "any"),
        dual=(
            "topo",
            lambda s: any("2×(2×1)" in str(v) or "2x(2x1)" in str(v) or "dual" in str(v).lower() for v in s),
        ),
        reign=("gt_reignitions", "sum"),
    )
    px, py = _albers_xy(p_grp["lon"].to_numpy(), p_grp["lat"].to_numpy())
    p_grp["px"], p_grp["py"] = px, py
    is_na_p = p_grp["na"].to_numpy(dtype=bool)
    is_du_p = p_grp["dual"].to_numpy()
    sz_p = np.clip(10.0 + 0.042 * np.sqrt(np.maximum(p_grp["reign"].to_numpy(), 1.0)) * 7.5, 11.0, 38.0)

    def _populate_albers_axis(ax_t, pt_scale: float = 1.0, state_lw: float = 0.42) -> None:
        ax_t.add_collection(
            PolyCollection(c_polys, facecolors=c_fcs, edgecolors="#E3E9EF", linewidths=0.13, zorder=1)
        )
        ax_t.add_collection(
            PolyCollection(s_polys, facecolors="none", edgecolors="#9AA9B6", linewidths=state_lw, zorder=2)
        )
        ax_t.scatter(
            px[~is_du_p & ~is_na_p],
            py[~is_du_p & ~is_na_p],
            s=sz_p[~is_du_p & ~is_na_p] * 0.62 * pt_scale,
            c=FJORD_MID,
            alpha=0.80,
            edgecolors=WHITE,
            linewidths=0.35,
            zorder=4,
        )
        ax_t.scatter(
            px[~is_du_p & is_na_p],
            py[~is_du_p & is_na_p],
            s=sz_p[~is_du_p & is_na_p] * 0.76 * pt_scale,
            c=ROSE,
            alpha=0.90,
            edgecolors=WHITE,
            linewidths=0.42,
            zorder=5,
        )
        ax_t.scatter(
            px[is_du_p & ~is_na_p],
            py[is_du_p & ~is_na_p],
            s=sz_p[is_du_p & ~is_na_p] * 0.90 * pt_scale,
            marker="D",
            c=FJORD_MID,
            alpha=0.94,
            edgecolors=WHITE,
            linewidths=0.46,
            zorder=6,
        )
        ax_t.scatter(
            px[is_du_p & is_na_p],
            py[is_du_p & is_na_p],
            s=sz_p[is_du_p & is_na_p] * 0.98 * pt_scale,
            marker="D",
            c=ROSE,
            alpha=0.96,
            edgecolors=WHITE,
            linewidths=0.52,
            zorder=7,
        )

    _populate_albers_axis(ax_map, pt_scale=0.92, state_lw=0.42)
    guad = p_grp[p_grp["plant_code"] == 55153]
    if not guad.empty:
        gx, gy = float(guad["px"].iloc[0]), float(guad["py"].iloc[0])
        ax_map.scatter([gx], [gy], s=76, marker="*", facecolor=OCHRE, edgecolor=CHARCOAL, lw=0.55, zorder=8)
        ax_map.annotate(
            "Guadalupe (b)",
            xy=(gx, gy),
            xytext=(gx - 0.16, gy - 0.088),
            fontsize=6.1,
            fontweight="bold",
            color=CHARCOAL,
            arrowprops=dict(arrowstyle="-", color=CHARCOAL, lw=0.60),
            zorder=9,
        )
    ax_map.autoscale_view()

    insets_spec = [
        ("CA Basins", (-122.8, -115.6), (32.6, 38.8), [0.032, 0.494, 0.142, 0.086]),
        ("TX ERCOT", (-100.0, -93.8), (27.6, 33.6), [0.188, 0.494, 0.142, 0.086]),
        ("NE Corridor", (-77.8, -70.6), (38.6, 42.9), [0.344, 0.494, 0.142, 0.086]),
    ]
    for z_lbl, (lon0, lon1), (lat0, lat1), rect_z in insets_spec:
        corners_lon = np.array([lon0, lon1, lon1, lon0])
        corners_lat = np.array([lat0, lat0, lat1, lat1])
        zx, zy = _albers_xy(corners_lon, corners_lat)
        xlo, xhi = float(zx.min()), float(zx.max())
        ylo, yhi = float(zy.min()), float(zy.max())
        ax_map.add_patch(
            Rectangle(
                (xlo, ylo),
                xhi - xlo,
                yhi - ylo,
                facecolor="none",
                edgecolor=SLATE_DARK,
                lw=0.60,
                ls="--",
                zorder=8,
            )
        )
        ax_z = fig.add_axes(rect_z)
        _populate_albers_axis(ax_z, pt_scale=1.18, state_lw=0.50)
        if z_lbl == "TX ERCOT" and not guad.empty:
            ax_z.scatter([gx], [gy], s=74, marker="*", facecolor=OCHRE, edgecolor=CHARCOAL, lw=0.55, zorder=9)
        ax_z.set_xlim(xlo, xhi)
        ax_z.set_ylim(ylo, yhi)
        ax_z.set_xticks([])
        ax_z.set_yticks([])
        for sp_z in ax_z.spines.values():
            sp_z.set_visible(True)
            sp_z.set_color(MIST)
            sp_z.set_linewidth(0.55)
        ax_z.set_title(z_lbl, loc="left", fontsize=5.9, fontweight="bold", color=CHARCOAL, pad=2.2)
