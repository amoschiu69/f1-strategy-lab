"""Qualifying lap comparison: loading and aligning two drivers' telemetry.

Two laps are compared on a common distance grid (metres from the start line),
not on time, so "where on track" lines up for both drivers.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

QUALI_WORDS = ("Qualifying", "Shootout")


class SessionDataUnavailable(RuntimeError):
    """The session exists but its lap timing or telemetry could not be loaded."""


# ---------------------------------------------------------------- loading
def list_events(year: int) -> pd.DataFrame:
    """Completed events of a season that had a qualifying-type session."""
    import fastf1

    sched = fastf1.get_event_schedule(year, include_testing=False)
    now = pd.Timestamp(datetime.now(timezone.utc)).tz_localize(None)
    rows = []
    for _, ev in sched.iterrows():
        sessions = []
        for i in range(1, 6):
            name, date = ev.get(f"Session{i}"), ev.get(f"Session{i}DateUtc")
            if isinstance(name, str) and any(w in name for w in QUALI_WORDS):
                if pd.notna(date) and pd.Timestamp(date) < now:
                    sessions.append(name)
        if sessions:
            rows.append(dict(RoundNumber=int(ev["RoundNumber"]), EventName=ev["EventName"],
                             Location=ev.get("Location", ""), Sessions=sessions))
    return pd.DataFrame(rows)


def load_session(year: int, round_number: int, session_name: str, cache_dir: str = "data/fastf1_cache"):
    import os

    import fastf1

    os.makedirs(cache_dir, exist_ok=True)
    fastf1.Cache.enable_cache(cache_dir)
    s = fastf1.get_session(year, round_number, session_name)
    s.load(laps=True, telemetry=True, weather=False, messages=False)
    # FastF1 logs download failures instead of raising, leaving parts of the
    # session empty. Fail loudly here so a half-loaded session is never cached.
    missing = []
    for part in ("laps", "car_data", "pos_data"):
        try:
            data = getattr(s, part)
            if data is None or len(data) == 0:
                missing.append(part)
        except Exception:
            missing.append(part)
    if missing:
        raise SessionDataUnavailable(
            "Lap timing or telemetry for this session couldn't be downloaded. "
            "If the session was in the last few days the data may not be published yet; "
            "otherwise the F1 timing server may be busy. Try again in a minute or pick another session.")
    return s


def drivers_in_session(session) -> pd.DataFrame:
    """Drivers ordered by qualifying result, with team and team colour."""
    r = session.results.copy()
    r = r[r["Abbreviation"].astype(str).str.len() > 0]
    if "Position" in r:
        r = r.sort_values("Position", na_position="last")
    cols = [c for c in ["Abbreviation", "FullName", "TeamName", "TeamColor", "Position"] if c in r]
    return r[cols].reset_index(drop=True)


def fastest_lap(session, driver: str):
    """Fastest counted lap of a driver (deleted laps ignored); None if no time set."""
    laps = session.laps.pick_drivers(driver)
    if laps is None or len(laps) == 0:
        return None
    return laps.pick_fastest()


def lap_telemetry(lap) -> pd.DataFrame:
    """Distance, time, speed, throttle, brake, gear and position for one lap."""
    tel = lap.get_telemetry()
    if "Distance" not in tel:
        tel = tel.add_distance()
    out = pd.DataFrame({
        "Distance": tel["Distance"].to_numpy(float),
        "Time": (tel["Time"] - tel["Time"].iloc[0]).dt.total_seconds().to_numpy(),
        "Speed": tel["Speed"].to_numpy(float),
        "Throttle": tel["Throttle"].to_numpy(float),
        "Brake": tel["Brake"].astype(float).to_numpy() * 100,
        "Gear": tel["nGear"].to_numpy(float),
        "X": tel["X"].to_numpy(float),
        "Y": tel["Y"].to_numpy(float),
    })
    out = out.dropna(subset=["Distance", "Time"])
    out["Distance"] -= out["Distance"].iloc[0]
    # interpolation needs strictly increasing distance
    return out[out["Distance"].diff().fillna(1) > 0].reset_index(drop=True)


def lap_summary(lap) -> dict:
    def secs(v):
        return v.total_seconds() if pd.notna(v) else np.nan
    return {
        "LapTime": secs(lap["LapTime"]),
        "S1": secs(lap.get("Sector1Time")),
        "S2": secs(lap.get("Sector2Time")),
        "S3": secs(lap.get("Sector3Time")),
        "Compound": lap.get("Compound", ""),
        "TyreLife": lap.get("TyreLife", np.nan),
        "LapNumber": lap.get("LapNumber", np.nan),
    }


# ---------------------------------------------------------------- analysis
def align(tel_a: pd.DataFrame, tel_b: pd.DataFrame, lap_time_a: float | None = None,
          lap_time_b: float | None = None, n: int = 1500) -> pd.DataFrame:
    """Put both laps on one distance grid.

    The two telemetry traces measure slightly different lap lengths, so each
    is scaled to a shared length before interpolating. If official lap times
    are given, each trace's time axis is scaled to match them, so the final
    delta equals the official gap.
    """
    length = (tel_a["Distance"].iloc[-1] + tel_b["Distance"].iloc[-1]) / 2
    d = np.linspace(0, length, n)
    out = {"Distance": d}
    for tag, tel, lt in (("A", tel_a, lap_time_a), ("B", tel_b, lap_time_b)):
        dist = tel["Distance"].to_numpy() * length / tel["Distance"].iloc[-1]
        t = tel["Time"].to_numpy()
        if lt and np.isfinite(lt) and t[-1] > 0:
            t = t * lt / t[-1]
        out[f"Time{tag}"] = np.interp(d, dist, t)
        for ch in ("Speed", "Throttle", "Brake", "Gear", "X", "Y"):
            out[f"{ch}{tag}"] = np.interp(d, dist, tel[ch].to_numpy())
    df = pd.DataFrame(out)
    df["GearA"], df["GearB"] = df["GearA"].round(), df["GearB"].round()
    df["Delta"] = df["TimeB"] - df["TimeA"]  # > 0: driver B is behind
    return df


def minisectors(aligned: pd.DataFrame, n_sectors: int = 25) -> pd.DataFrame:
    """Split the lap into equal-length mini-sectors; who was faster in each."""
    edges = np.linspace(0, aligned["Distance"].iloc[-1], n_sectors + 1)
    ta = np.interp(edges, aligned["Distance"], aligned["TimeA"])
    tb = np.interp(edges, aligned["Distance"], aligned["TimeB"])
    da, db = np.diff(ta), np.diff(tb)
    return pd.DataFrame({
        "Sector": np.arange(1, n_sectors + 1),
        "Start": edges[:-1], "End": edges[1:],
        "TimeA": da, "TimeB": db,
        "Faster": np.where(da <= db, "A", "B"),
        "Gain": np.abs(da - db),
    })


def rotate(x, y, degrees: float):
    """Rotate track coordinates so the map matches the official orientation."""
    a = np.deg2rad(degrees)
    x, y = np.asarray(x), np.asarray(y)
    return x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)


def corners_on_grid(circuit_info, aligned: pd.DataFrame, tel_a: pd.DataFrame) -> pd.DataFrame:
    """Corner numbers with distances rescaled to the aligned grid."""
    if circuit_info is None or getattr(circuit_info, "corners", None) is None:
        return pd.DataFrame(columns=["Label", "Distance", "X", "Y"])
    c = circuit_info.corners.copy()
    scale = aligned["Distance"].iloc[-1] / tel_a["Distance"].iloc[-1]
    c["Label"] = c["Number"].astype(int).astype(str) + c.get("Letter", "").fillna("").astype(str)
    c["Distance"] = c["Distance"] * scale
    return c[(c["Distance"] >= 0) & (c["Distance"] <= aligned["Distance"].iloc[-1])][
        ["Label", "Distance", "X", "Y"]].reset_index(drop=True)
