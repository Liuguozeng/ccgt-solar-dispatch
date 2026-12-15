"""Readers for the empirical tables and model diagnostics."""

import json
from pathlib import Path

import pandas as pd


def load_table(data_dir, stem, *, columns=None):
    """Read a figure table. Geographic identifiers retain their leading zeros."""
    base = Path(data_dir)
    parquet = base / (stem + ".parquet")
    if parquet.is_file():
        frame = pd.read_parquet(parquet, columns=columns, engine="pyarrow")
        if "schedule_sha256" in frame:
            frame["schedule_sha256"] = frame["schedule_sha256"].map(bytes.hex)
        return frame
    types = {"geoid_fips5": str, "state_fips": str, "county_fips": str}
    kwargs = {"dtype": types, "usecols": columns, "low_memory": False}
    if int(pd.__version__.split(".")[0]) < 3:
        kwargs["float_precision"] = "round_trip"
    return pd.read_csv(base / (stem + ".csv"), **kwargs)


def load_qr_diagnostics(data_dir):
    """Read the eight fitted heads' thin-QR upper-triangular factors with unit weights."""
    return json.loads((Path(data_dir) / "model_diagnostics_qr.json").read_text(encoding="utf-8"))


def load_owner_inference_inputs(data_dir):
    """Read owner gains, entry counts and topology assignments for label permutations."""
    return json.loads((Path(data_dir) / "owner_inference_inputs.json").read_text(encoding="utf-8"))


def matched_forecasts(df):
    """Prefer zero_shot_matched over full zero_shot when comparing adaptation modes on identical tasks."""
    out = []
    for keys, grp in df.groupby(
        ["cohort", "season_filter", "adaptation_mode", "scope", "model_name"], dropna=False
    ):
        if keys[2] == "zero_shot" and (grp["variant"] == "zero_shot_matched").any():
            selected = grp[grp["variant"] == "zero_shot_matched"]
        else:
            selected = grp
        if len(selected) != 1:
            raise ValueError(f"Expected one unique forecast row for {keys}, found {len(selected)}")
        out.append(selected.iloc[0])
    return pd.DataFrame(out).reset_index(drop=True)
