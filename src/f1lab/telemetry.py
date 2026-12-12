"""Qualifying lap comparison: loading and aligning two drivers' telemetry.

Two laps are compared on a common distance grid (metres from the start line),
not on time, so "where on track" lines up for both drivers.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

QUALI_WORDS = ("Qualifying", "Shootout")
SAVED_DIR = Path(__file__).resolve().parents[2] / "data" / "laps"


class SessionDataUnavailable(RuntimeError):
    """The session exists but its lap timing or telemetry could not be loaded."""


# ---------------------------------------------------------------- loading
def list_events(year: int, data_dir: str | Path | None = None) -> pd.DataFrame:
    """Completed events of a season that had a qualifying-type session.

    Sessions saved with scripts/build_lap_data.py are always listed (and
    marked Saved=True), even if the live schedule can't be fetched.
    """
    data_dir = Path(data_dir) if data_dir is not None else SAVED_DIR
    saved = saved_index(year, data_dir)
    try:
        live = _live_events(year)
    except Exception:
        live = pd.DataFrame(columns=["RoundNumber", "EventName", "Location", "Sessions"])
    rows = {int(r.RoundNumber): dict(r._asdict()) for r in live.itertuples(index=False)}
    for r in saved.itertuples(index=False):
        row = rows.setdefault(int(r.RoundNumber), dict(RoundNumber=int(r.RoundNumber), EventName=r.EventName,
                                                       Location="", Sessions=[]))
        if r.Session not in row["Sessions"]:
            row["Sessions"] = list(row["Sessions"]) + [r.Session]
    out = pd.DataFrame(sorted(rows.values(), key=lambda d: d["RoundNumber"]))
    if out.empty:
        return pd.DataFrame(columns=["RoundNumber", "EventName", "Location", "Sessions", "SavedSessions"])
    saved_map = saved.groupby("RoundNumber")["Session"].apply(list).to_dict() if len(saved) else {}
    out["SavedSessions"] = out["RoundNumber"].map(lambda r: saved_map.get(r, []))
    return out.reset_index(drop=True)


def _live_events(year: int) -> pd.DataFrame:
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
            "If the session was in the last few days the data may not be published yet. "
            "On the hosted website, live downloads from F1 are often blocked: pick a race marked ⚡ "
            "(saved in the app), or run the app on your own computer.")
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


def corners_on_grid(corners: pd.DataFrame | None, aligned: pd.DataFrame, tel_a: pd.DataFrame) -> pd.DataFrame:
    """Corner numbers with distances rescaled to the aligned grid."""
    if corners is None or len(corners) == 0:
        return pd.DataFrame(columns=["Label", "Distance", "X", "Y"])
    c = corners.copy()
    scale = aligned["Distance"].iloc[-1] / tel_a["Distance"].iloc[-1]
    c["Label"] = c["Number"].astype(int).astype(str) + c.get("Letter", "").fillna("").astype(str)
    c["Distance"] = c["Distance"] * scale
    return c[(c["Distance"] >= 0) & (c["Distance"] <= aligned["Distance"].iloc[-1])][
        ["Label", "Distance", "X", "Y"]].reset_index(drop=True)


# ---------------------------------------------------------------- session data
@dataclass
class SessionData:
    """Everything the app needs from one session: drivers, each driver's
    fastest-lap telemetry and summary, and the circuit's corners."""
    year: int
    round_number: int
    event_name: str
    session_name: str
    drivers: pd.DataFrame
    laps: dict = field(default_factory=dict)      # driver -> (telemetry DataFrame, summary dict)
    corners: pd.DataFrame | None = None
    rotation: float = 0.0
    source: str = "live"                            # "live" (FastF1) or "saved" (files in the repo)

    def lap(self, driver: str):
        return self.laps.get(driver, (None, None))


def session_data_from_fastf1(year: int, round_number: int, session_name: str,
                             cache_dir: str = "data/fastf1_cache") -> SessionData:
    s = load_session(year, round_number, session_name, cache_dir)
    drivers = drivers_in_session(s)
    laps = {}
    for drv in drivers["Abbreviation"]:
        try:
            lap = fastest_lap(s, drv)
            if lap is not None:
                laps[drv] = (lap_telemetry(lap), lap_summary(lap))
        except Exception:
            continue  # one driver's bad telemetry shouldn't sink the session
    try:
        ci = s.get_circuit_info()
        corners = ci.corners[["Number", "Letter", "Distance", "X", "Y"]].copy()
        rotation = float(ci.rotation)
    except Exception:
        corners, rotation = None, 0.0
    try:
        event_name = s.event["EventName"]
    except Exception:
        event_name = f"Round {round_number}"
    return SessionData(year, round_number, event_name, session_name, drivers, laps, corners, rotation, "live")


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _paths(year: int, round_number: int, session_name: str, data_dir: str | Path | None = None):
    data_dir = Path(data_dir) if data_dir is not None else SAVED_DIR
    stem = Path(data_dir) / str(year) / f"{round_number:02d}_{_slug(session_name)}"
    return stem.with_suffix(".parquet"), stem.with_suffix(".json")


def save_session_data(sd: SessionData, data_dir: str | Path | None = None) -> Path:
    """Write telemetry (parquet, float32) + metadata (json) for one session."""
    data_dir = Path(data_dir) if data_dir is not None else SAVED_DIR
    pq, js = _paths(sd.year, sd.round_number, sd.session_name, data_dir)
    pq.parent.mkdir(parents=True, exist_ok=True)
    frames = [tel.astype("float32").assign(Driver=drv) for drv, (tel, _) in sd.laps.items()]
    pd.concat(frames, ignore_index=True).to_parquet(pq, index=False)

    def clean(v):
        if isinstance(v, (np.floating, float)):
            return None if not np.isfinite(v) else float(v)
        if isinstance(v, (np.integer,)):
            return int(v)
        return v
    meta = {
        "year": sd.year, "round_number": sd.round_number, "event_name": sd.event_name,
        "session_name": sd.session_name, "rotation": sd.rotation,
        "drivers": [{k: clean(v) for k, v in r.items()} for r in sd.drivers.to_dict("records")],
        "summaries": {drv: {k: clean(v) for k, v in summ.items()} for drv, (_, summ) in sd.laps.items()},
        "corners": None if sd.corners is None else
        [{k: clean(v) for k, v in r.items()} for r in sd.corners.to_dict("records")],
    }
    js.write_text(json.dumps(meta, indent=1))
    return pq


def load_saved_session(year: int, round_number: int, session_name: str,
                       data_dir: str | Path | None = None) -> SessionData | None:
    data_dir = Path(data_dir) if data_dir is not None else SAVED_DIR
    pq, js = _paths(year, round_number, session_name, data_dir)
    if not (pq.exists() and js.exists()):
        return None
    meta = json.loads(js.read_text())
    tel = pd.read_parquet(pq)
    laps = {}
    for drv, g in tel.groupby("Driver", sort=False):
        summ = {k: (np.nan if v is None else v) for k, v in meta["summaries"].get(drv, {}).items()}
        laps[drv] = (g.drop(columns="Driver").astype("float64").reset_index(drop=True), summ)
    corners = pd.DataFrame(meta["corners"]) if meta.get("corners") else None
    return SessionData(meta["year"], meta["round_number"], meta["event_name"], meta["session_name"],
                       pd.DataFrame(meta["drivers"]), laps, corners, meta.get("rotation") or 0.0, "saved")


def saved_index(year: int, data_dir: str | Path | None = None) -> pd.DataFrame:
    """Sessions saved for a season: RoundNumber, EventName, Session."""
    data_dir = Path(data_dir) if data_dir is not None else SAVED_DIR
    rows = []
    for js in sorted((Path(data_dir) / str(year)).glob("*.json")):
        if not js.with_suffix(".parquet").exists():
            continue
        try:
            m = json.loads(js.read_text())
            rows.append(dict(RoundNumber=int(m["round_number"]), EventName=m["event_name"], Session=m["session_name"]))
        except Exception:
            continue
    return pd.DataFrame(rows, columns=["RoundNumber", "EventName", "Session"])


def get_session_data(year: int, round_number: int, session_name: str,
                     data_dir: str | Path | None = None) -> SessionData:
    """Saved copy if there is one, otherwise download live with FastF1."""
    data_dir = Path(data_dir) if data_dir is not None else SAVED_DIR
    saved = load_saved_session(year, round_number, session_name, data_dir)
    if saved is not None:
        return saved
    return session_data_from_fastf1(year, round_number, session_name)
