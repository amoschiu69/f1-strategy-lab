"""Loading and cleaning race lap data.

Real data comes from FastF1 (https://docs.fastf1.dev), which downloads official
F1 timing and caches it locally. The cleaning rules below turn raw laps into
"representative racing laps": the ones that tell you about tyre and fuel
behaviour, not about pit stops, safety cars or traffic incidents.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DRY_COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]

# Columns the rest of the project relies on, whatever the source.
LAP_COLUMNS = [
    "Driver", "Team", "LapNumber", "Stint", "Compound", "TyreLife",
    "LapTimeSeconds", "IsPitLap", "IsGreen", "TrackTemp",
]


def load_fastf1_laps(year: int, gp: str | int, session: str = "R",
                     cache_dir: str | Path = "data/fastf1_cache") -> tuple[pd.DataFrame, int]:
    """Download one session with FastF1 and return (laps, total race laps)."""
    import fastf1  # imported lazily so offline/synthetic runs don't need it

    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))
    s = fastf1.get_session(year, gp, session)
    s.load(laps=True, telemetry=False, weather=True, messages=False)

    laps = s.laps.copy()
    out = pd.DataFrame({
        "Driver": laps["Driver"],
        "Team": laps["Team"],
        "LapNumber": laps["LapNumber"].astype(float),
        "Stint": laps["Stint"].astype(float),
        "Compound": laps["Compound"].astype(str).str.upper(),
        "TyreLife": laps["TyreLife"].astype(float),
        "LapTimeSeconds": laps["LapTime"].dt.total_seconds(),
        "IsPitLap": laps["PitInTime"].notna() | laps["PitOutTime"].notna(),
        # TrackStatus is a string of status codes seen during the lap; "1" = green only.
        "IsGreen": laps["TrackStatus"].astype(str).str.fullmatch("1"),
        "IsAccurate": laps["IsAccurate"].fillna(False),
    })

    # Attach track temperature (nearest weather sample to the lap start).
    try:
        w = s.weather_data[["Time", "TrackTemp"]].sort_values("Time")
        starts = laps[["LapStartTime"]].assign(_i=np.arange(len(laps))).dropna().sort_values("LapStartTime")
        m = pd.merge_asof(starts, w, left_on="LapStartTime", right_on="Time", direction="nearest")
        out["TrackTemp"] = m.set_index("_i")["TrackTemp"].reindex(np.arange(len(laps))).values
    except Exception:
        out["TrackTemp"] = np.nan

    total_laps = int(np.nanmax(out["LapNumber"]))
    return out.reset_index(drop=True), total_laps


def clean_laps(laps: pd.DataFrame, slow_threshold: float = 1.07) -> pd.DataFrame:
    """Keep representative green-flag racing laps on dry tyres.

    Drops: lap 1, pit in/out laps, any non-green lap (SC/VSC/yellow/red),
    non-dry compounds, missing times, and laps slower than `slow_threshold`
    x the driver's median (traffic, mistakes, damage).
    """
    df = laps.copy()
    df = df[df["LapTimeSeconds"].notna() & df["TyreLife"].notna()]
    df = df[df["LapNumber"] > 1]
    df = df[~df["IsPitLap"].astype(bool)]
    df = df[df["IsGreen"].astype(bool)]
    df = df[df["Compound"].isin(DRY_COMPOUNDS)]
    if "IsAccurate" in df:
        df = df[df["IsAccurate"].astype(bool)]

    med = df.groupby("Driver")["LapTimeSeconds"].transform("median")
    df = df[df["LapTimeSeconds"] <= med * slow_threshold]

    # Drivers with too few clean laps give unstable driver effects.
    counts = df.groupby("Driver")["LapNumber"].transform("size")
    df = df[counts >= 10]
    return df.reset_index(drop=True)


def estimate_pit_loss(laps: pd.DataFrame) -> float:
    """Time lost to one pit stop, estimated from the race itself.

    For every stop: (in-lap + out-lap) minus two of that driver's median green
    racing laps. The median across all stops is robust to slow stops.
    """
    df = laps.sort_values(["Driver", "LapNumber"]).copy()
    racing = clean_laps(laps).groupby("Driver")["LapTimeSeconds"].median()
    losses = []
    for drv, g in df.groupby("Driver"):
        if drv not in racing:
            continue
        g = g.set_index("LapNumber")
        stint_change = g["Stint"].diff().fillna(0) > 0  # first lap of a new stint = out-lap
        for out_lap in g.index[stint_change]:
            in_lap = out_lap - 1
            if in_lap not in g.index:
                continue
            pair = g.loc[[in_lap, out_lap]]
            if not pair["IsGreen"].all() or pair["LapTimeSeconds"].isna().any():
                continue  # stops under SC/VSC are cheaper; exclude from the green-flag estimate
            losses.append(pair["LapTimeSeconds"].sum() - 2 * racing[drv])
    losses = [x for x in losses if 5 < x < 60]
    return float(np.median(losses)) if losses else 22.0
