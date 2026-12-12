"""Stand-in for the fastf1 package, used only by the tests.

Generates a plausible synthetic qualifying session so the Streamlit app can be
exercised without network access. Put tests/fake_fastf1 first on sys.path.
"""
import numpy as np
import pandas as pd

FAKE = True
CORNERS = [(450, 0.55), (1300, 0.35), (1500, 0.6), (2300, 0.25), (3100, 0.5), (3600, 0.7), (4400, 0.3)]
LENGTH = 5000.0
DRIVERS = [("VER", "Max Verstappen", "Red Bull Racing", 1.000), ("NOR", "Lando Norris", "McLaren", 1.002),
           ("LEC", "Charles Leclerc", "Ferrari", 1.004), ("PIA", "Oscar Piastri", "McLaren", 1.005)]


class Cache:
    @staticmethod
    def enable_cache(*a, **k):
        pass


def get_event_schedule(year, include_testing=False):
    rows = []
    for r, name in enumerate(["Bahrain Grand Prix", "Saudi Arabian Grand Prix", "Australian Grand Prix"], 1):
        d = pd.Timestamp(f"{year}-03-0{r}") if year < 2100 else pd.Timestamp("2200-01-01")
        row = dict(RoundNumber=r, EventName=name, Location=name.split()[0])
        names = ["Practice 1", "Practice 2", "Practice 3", "Qualifying", "Race"]
        if r == 2:
            names = ["Practice 1", "Sprint Qualifying", "Sprint", "Qualifying", "Race"]
        for i, n in enumerate(names, 1):
            row[f"Session{i}"] = n
            row[f"Session{i}DateUtc"] = d + pd.Timedelta(hours=i)
        rows.append(row)
    return pd.DataFrame(rows)


def _speed(s, skill, rng):
    v = np.full_like(s, 320.0)
    for pos, sev in CORNERS:
        dip = (320 * sev) * np.exp(-((s - pos) / 110.0) ** 2)
        v = np.minimum(v, 320 - dip * (1 + (skill - 1) * 40 * rng.uniform(0.5, 1.5)))
    return np.clip(v, 70, 340)


class Lap(dict):
    def __init__(self, drv, skill, seed):
        rng = np.random.default_rng(seed)
        s = np.linspace(0, LENGTH, 20001)
        v = _speed(s, skill, rng) / 3.6
        t = np.concatenate([[0], np.cumsum(np.diff(s) / v[1:])])
        ts = np.arange(0, t[-1], 0.22)
        dist = np.interp(ts, t, s)
        spd = np.interp(dist, s, v * 3.6)
        accel = np.gradient(spd)
        theta = dist / LENGTH * 2 * np.pi
        self.tel = pd.DataFrame({
            "Distance": dist, "Time": pd.to_timedelta(ts, unit="s"), "Speed": spd,
            "Throttle": np.where(accel >= 0, 100, 0) * (spd > 90) + np.where(accel >= 0, 0, 0),
            "Brake": accel < -2, "nGear": np.clip(np.round(spd / 42), 1, 8),
            "X": 4000 * np.cos(theta) + 600 * np.cos(3 * theta), "Y": 2000 * np.sin(theta)})
        lt = float(t[-1])
        super().__init__(LapTime=pd.Timedelta(seconds=lt), Sector1Time=pd.Timedelta(seconds=lt * 0.31),
                         Sector2Time=pd.Timedelta(seconds=lt * 0.38), Sector3Time=pd.Timedelta(seconds=lt * 0.31),
                         Compound="SOFT", TyreLife=2.0, LapNumber=14.0, Driver=drv)

    def get_telemetry(self):
        return self.tel.copy()


class _DriverLaps:
    def __init__(self, lap):
        self.lap = lap

    def __len__(self):
        return 0 if self.lap is None else 1

    def pick_fastest(self):
        return self.lap


class _Laps:
    def __init__(self, laps):
        self.laps = laps

    def __len__(self):
        return len(self.laps)

    def pick_drivers(self, d):
        return _DriverLaps(self.laps.get(d))


class _Circuit:
    def __init__(self):
        theta = np.array([p for p, _ in CORNERS]) / LENGTH * 2 * np.pi
        self.corners = pd.DataFrame({"Number": np.arange(1, len(CORNERS) + 1), "Letter": "",
                                     "Distance": [p for p, _ in CORNERS],
                                     "X": 4000 * np.cos(theta) + 600 * np.cos(3 * theta),
                                     "Y": 2000 * np.sin(theta), "Angle": 0.0})
        self.rotation = 90.0


class Session:
    def __init__(self, year, rnd, name):
        self.year, self.rnd, self.name = year, rnd, name

    def load(self, **k):
        self.results = pd.DataFrame([dict(Abbreviation=a, FullName=f, TeamName=t, TeamColor="",
                                          Position=float(i + 1)) for i, (a, f, t, _) in enumerate(DRIVERS)])
        if self.rnd == 3 and self.name == "Qualifying" and self.year == 2018:
            return  # simulate a failed timing download: results only
        self.car_data = self.pos_data = {"VER": 1}
        laps = {a: Lap(a, sk, i) for i, (a, _, _, sk) in enumerate(DRIVERS) if a != "PIA"}  # PIA: no time
        self.laps = _Laps(laps)

    def get_circuit_info(self):
        return _Circuit()


def get_session(year, rnd, name):
    return Session(year, rnd, name)
