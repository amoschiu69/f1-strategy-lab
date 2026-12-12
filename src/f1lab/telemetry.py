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
        try:
            live = _ti_events(year)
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


def _ti_events(year: int) -> pd.DataFrame:
    """Backup calendar: Grand Prix folders in the TracingInsights repo for that season.
    Round numbers aren't known here, so events are numbered alphabetically."""
    import requests

    r = requests.get(f"https://api.github.com/repos/TracingInsights/{year}/git/trees/HEAD", timeout=20)
    r.raise_for_status()
    names = sorted(t["path"] for t in r.json().get("tree", [])
                   if t["type"] == "tree" and t["path"].endswith("Grand Prix"))
    return pd.DataFrame({"RoundNumber": range(1, len(names) + 1), "EventName": names,
                         "Location": "", "Sessions": [["Qualifying"] for _ in names]})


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
            "Since October 2026 F1 requires an F1TV login for this data (FastF1 >= 3.9 supports it).")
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


def get_session_data(year: int, round_number: int, session_name: str, event_name: str | None = None,
                     data_dir: str | Path | None = None) -> SessionData:
    """Where the data comes from, in order:

    1. a copy saved in this repo (data/laps/, made by scripts/build_lap_data.py)
    2. TracingInsights' public F1 data on GitHub (free, no login)
    3. FastF1 directly from F1 (since Oct 2026 this needs an F1TV login)
    """
    data_dir = Path(data_dir) if data_dir is not None else SAVED_DIR
    saved = load_saved_session(year, round_number, session_name, data_dir)
    if saved is not None:
        return saved
    errors = []
    if event_name:
        try:
            return session_data_from_tracinginsights(year, round_number, event_name, session_name)
        except Exception as e:
            errors.append(f"TracingInsights: {e}")
    try:
        return session_data_from_fastf1(year, round_number, session_name)
    except Exception as e:
        errors.append(f"FastF1: {e}")
    raise SessionDataUnavailable(
        "No lap data could be loaded for this session. "
        "If it was in the last day or so, the public data may not be uploaded yet. Details: " + " | ".join(errors))


# ---------------------------------------------------------------- TracingInsights source
TI_BASE = "https://raw.githubusercontent.com/TracingInsights/{year}/main/{event}/{session}/"


def _ti_get(url: str, session=None, timeout: float = 20.0):
    import requests

    r = (session or requests).get(url, timeout=timeout)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.json()


def _num(v):
    """TracingInsights stores missing values as the string 'None'."""
    if v is None or v == "None" or v == "":
        return np.nan
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def _ti_fastest(laptimes: dict) -> dict | None:
    """Fastest counted lap: valid time, not deleted; personal-best laps preferred."""
    n = len(laptimes.get("lap", []))
    rows = []
    for i in range(n):
        t = _num(laptimes["time"][i])
        deleted = bool(laptimes.get("del", [False] * n)[i] in (True, "True"))
        if np.isfinite(t) and not deleted:
            rows.append(dict(i=i, time=t, pb=laptimes.get("pb", [False] * n)[i] in (True, "True")))
    if not rows:
        return None
    pool = [r for r in rows if r["pb"]] or rows
    best = min(pool, key=lambda r: r["time"])
    i = best["i"]
    col = lambda k: laptimes.get(k, [None] * n)[i]  # noqa: E731
    return {"LapTime": best["time"], "S1": _num(col("s1")), "S2": _num(col("s2")), "S3": _num(col("s3")),
            "Compound": col("compound") or "", "TyreLife": _num(col("life")),
            "LapNumber": _num(col("lap"))}


def _ti_telemetry(tel: dict) -> pd.DataFrame:
    t = tel.get("tel", tel)
    df = pd.DataFrame({
        "Distance": [_num(v) for v in t["distance"]],
        "Time": [_num(v) for v in t["time"]],
        "Speed": [_num(v) for v in t["speed"]],
        "Throttle": [_num(v) for v in t["throttle"]],
        "Brake": [_num(v) for v in t["brake"]],
        "Gear": [_num(v) for v in t["gear"]],
        "X": [_num(v) for v in t["x"]],
        "Y": [_num(v) for v in t["y"]],
    }).dropna(subset=["Distance", "Time"])
    df["Brake"] = (df["Brake"].fillna(0) > 0).astype(float) * 100
    df["Throttle"] = df["Throttle"].clip(0, 100)
    df["Time"] -= df["Time"].iloc[0]
    df["Distance"] -= df["Distance"].iloc[0]
    df = df.ffill().bfill()
    return df[df["Distance"].diff().fillna(1) > 0].reset_index(drop=True)


def session_data_from_tracinginsights(year: int, round_number: int, event_name: str,
                                      session_name: str, workers: int = 8) -> SessionData:
    """Load a session from TracingInsights' public GitHub data (Apache-2.0)."""
    from concurrent.futures import ThreadPoolExecutor
    from urllib.parse import quote

    import requests

    base = TI_BASE.format(year=year, event=quote(event_name), session=quote(session_name))
    http = requests.Session()
    info = _ti_get(base + "drivers.json", http)
    if not info or not info.get("drivers"):
        raise SessionDataUnavailable(f"not found in TracingInsights/{year} ({event_name} / {session_name})")
    drv_list = info["drivers"]
    drivers = pd.DataFrame({
        "Abbreviation": [d["driver"] for d in drv_list],
        "FullName": [f"{d.get('fn', '')} {d.get('ln', '')}".strip() for d in drv_list],
        "TeamName": [d.get("team", "") for d in drv_list],
        "TeamColor": [d.get("tc", "") for d in drv_list],
        "Position": [float(i + 1) for i in range(len(drv_list))],  # file lists drivers in classification order
    })

    def one(drv):
        lt = _ti_get(base + quote(drv) + "/laptimes.json", http)
        summ = _ti_fastest(lt) if lt else None
        if summ is None:
            return drv, None
        tel = _ti_get(base + quote(drv) + f"/{int(summ['LapNumber'])}_tel.json", http)
        if not tel:
            return drv, None
        return drv, (_ti_telemetry(tel), summ)

    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(one, drivers["Abbreviation"]))
    laps = {d: v for d, v in results if v is not None and len(v[0]) > 50}
    if len(laps) < 2:
        raise SessionDataUnavailable("fewer than two drivers have lap telemetry in TracingInsights")

    corners, rotation = None, 0.0
    try:
        c = _ti_get(base + "corners.json", http)
        if c:
            corners = pd.DataFrame({"Number": c["CornerNumber"], "Letter": c.get("CornerLetter", [""] * len(c["CornerNumber"])),
                                    "Distance": c["Distance"], "X": c["X"], "Y": c["Y"]})
            rotation = float(c.get("Rotation", 0.0) or 0.0)
    except Exception:
        pass
    return SessionData(year, round_number, event_name, session_name, drivers, laps, corners, rotation,
                       "tracinginsights")


# ---------------------------------------------------------------- plain-English insights
def corner_zones(aligned: pd.DataFrame, corners: pd.DataFrame) -> pd.DataFrame:
    """Split the lap into one zone per corner (boundaries halfway between
    corners) and measure time gained in each. Gain > 0 means driver A gained."""
    d_end = aligned["Distance"].iloc[-1]
    if corners is None or len(corners) == 0:
        return pd.DataFrame(columns=["Label", "Start", "End", "Gain"])
    c = corners.sort_values("Distance").reset_index(drop=True)
    mids = ((c["Distance"].values[:-1] + c["Distance"].values[1:]) / 2).tolist()
    starts = [0.0] + mids
    ends = mids + [d_end]
    delta_at = lambda x: float(np.interp(x, aligned["Distance"], aligned["Delta"]))  # noqa: E731
    return pd.DataFrame({
        "Label": ["Turn " + str(l) for l in c["Label"]],
        "Start": starts, "End": ends,
        "Gain": [delta_at(e) - delta_at(s) for s, e in zip(starts, ends)],
    })


def where(distance: float, corners: pd.DataFrame | None) -> str:
    """Describe a point on the lap in words, e.g. 'Turn 4' or 'between Turn 9 and Turn 10'."""
    if corners is None or len(corners) == 0:
        return f"{distance:,.0f} m into the lap"
    c = corners.sort_values("Distance")
    dist = c["Distance"].to_numpy()
    labels = c["Label"].astype(str).to_numpy()
    i = int(np.argmin(np.abs(dist - distance)))
    if abs(dist[i] - distance) < 120:
        return f"Turn {labels[i]}"
    before = np.where(dist < distance)[0]
    after = np.where(dist > distance)[0]
    if len(before) and len(after):
        return f"between Turn {labels[before[-1]]} and Turn {labels[after[0]]}"
    if len(after):
        return f"before Turn {labels[after[0]]}"
    return f"after Turn {labels[before[-1]]}"
