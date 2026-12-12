"""Smoke tests for the Streamlit lap-comparison app, using a fake fastf1."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
FAKE = str(ROOT / "tests" / "fake_fastf1")


@pytest.fixture
def fake_fastf1(monkeypatch):
    real = sys.modules.pop("fastf1", None)
    monkeypatch.syspath_prepend(FAKE)
    monkeypatch.syspath_prepend(str(ROOT / "src"))
    import fastf1  # noqa: F401  (the fake)
    assert getattr(fastf1, "FAKE", False)
    # keep app tests offline: no TracingInsights downloads
    from f1lab import telemetry as T

    def no_ti(*a, **k):
        raise T.SessionDataUnavailable("disabled in tests")
    monkeypatch.setattr(T, "session_data_from_tracinginsights", no_ti)
    yield
    sys.modules.pop("fastf1", None)
    if real is not None:
        sys.modules["fastf1"] = real


def _app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60)


def test_app_renders_comparison(fake_fastf1):
    at = _app().run()
    assert not at.exception, at.exception
    assert any("VER vs NOR" in t.value for t in at.title)
    assert len(at.get("plotly_chart")) == 2


def test_same_driver_and_missing_lap(fake_fastf1):
    at = _app().run()
    at.selectbox[3].set_value(0).run()          # Driver B = Driver A
    assert any("two different drivers" in w.value for w in at.warning)
    at.selectbox[3].set_value(3).run()          # PIA has no counted lap
    assert any("No counted lap" in w.value for w in at.warning)


def test_align_matches_official_gap(fake_fastf1):
    import fastf1
    from f1lab import telemetry as T
    s = fastf1.get_session(2024, 1, "Qualifying"); s.load()
    la, lb = T.fastest_lap(s, "VER"), T.fastest_lap(s, "NOR")
    ta, tb = T.lap_telemetry(la), T.lap_telemetry(lb)
    sa, sb = T.lap_summary(la), T.lap_summary(lb)
    al = T.align(ta, tb, sa["LapTime"], sb["LapTime"])
    assert np.isclose(al["Delta"].iloc[-1], sb["LapTime"] - sa["LapTime"], atol=1e-6)
    ms = T.minisectors(al, 25)
    assert np.isclose(ms["TimeB"].sum() - ms["TimeA"].sum(), al["Delta"].iloc[-1])


def test_half_loaded_session_raises(fake_fastf1):
    from f1lab import telemetry as T
    with pytest.raises(T.SessionDataUnavailable):
        T.load_session(2018, 3, "Qualifying", cache_dir="/tmp/fake_cache")


def test_app_shows_friendly_message_when_data_missing(fake_fastf1):
    at = _app().run()
    at.selectbox[0].set_value(2018).run()   # last round (3) is the broken one
    assert not at.exception, at.exception
    assert any("couldn't be downloaded" in w.value for w in at.warning)


def test_saved_session_roundtrip(fake_fastf1, tmp_path):
    from f1lab import telemetry as T
    live = T.session_data_from_fastf1(2024, 1, "Qualifying", cache_dir=str(tmp_path / "c"))
    T.save_session_data(live, tmp_path)
    saved = T.load_saved_session(2024, 1, "Qualifying", tmp_path)
    assert saved.source == "saved" and set(saved.laps) == set(live.laps)
    tl, sl = live.lap("VER")
    ts, ss = saved.lap("VER")
    assert np.allclose(tl["Speed"], ts["Speed"], atol=0.01)
    assert np.isclose(sl["LapTime"], ss["LapTime"])
    assert list(saved.drivers["Abbreviation"]) == list(live.drivers["Abbreviation"])
    assert saved.corners is not None and saved.rotation == live.rotation
    idx = T.saved_index(2024, tmp_path)
    assert list(idx["Session"]) == ["Qualifying"]


def test_build_script_saves_and_skips(fake_fastf1, tmp_path, monkeypatch, capsys):
    from f1lab import telemetry as T
    monkeypatch.setattr(T, "SAVED_DIR", tmp_path)
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_lap_data
    build_lap_data.main(["--year", "2024", "--gp", "Bahrain", "--cache", str(tmp_path / "c")])
    assert "1 saved" in capsys.readouterr().out
    build_lap_data.main(["--year", "2024", "--gp", "Bahrain", "--cache", str(tmp_path / "c")])
    assert "1 skipped" in capsys.readouterr().out


def test_app_works_from_saved_data_when_f1_unreachable(fake_fastf1, tmp_path, monkeypatch):
    """The hosted-site situation: schedule and timing downloads all fail."""
    import fastf1
    from f1lab import telemetry as T
    sd = T.session_data_from_fastf1(2025, 1, "Qualifying", cache_dir=str(tmp_path / "c"))
    sd.event_name = "Bahrain Grand Prix"
    T.save_session_data(sd, tmp_path)

    def down(*a, **k):
        raise ConnectionError("blocked")
    monkeypatch.setattr(fastf1, "get_event_schedule", down)
    monkeypatch.setattr(fastf1, "get_session", down)
    monkeypatch.setattr(T, "SAVED_DIR", tmp_path)

    at = _app().run()
    at.selectbox[0].set_value(2025).run()
    assert not at.exception, at.exception
    titles = [t.value for t in at.title]
    assert any("VER vs NOR" in t and "Bahrain" in t for t in titles), titles
    assert len(at.get("plotly_chart")) == 2


def test_tracinginsights_parsing():
    sys.path.insert(0, str(ROOT / "src"))
    from f1lab import telemetry as T
    laps = {"lap": [1, 2, 3, 4], "time": ["None", 90.5, 89.9, 90.1], "del": [False, False, True, False],
            "pb": [False, True, True, False], "s1": ["None", 28.0, 27.9, 28.1], "s2": [1, 2, 3, 4],
            "s3": [1, 2, 3, 4], "compound": ["SOFT"] * 4, "life": [1, 2, 3, 4]}
    best = T._ti_fastest(laps)
    assert best["LapNumber"] == 2 and best["LapTime"] == 90.5  # lap 3 deleted, lap 4 not a PB
    tel = {"tel": {"distance": [0.5, 3, 3, 10], "time": [0.0, 0.1, 0.15, 0.3], "speed": [80, 90, 91, 100],
                   "throttle": [100, 100, 101, 100], "brake": [0, 1, 0, 0], "gear": [2, 2, 2, 3],
                   "x": [0, 1, 1, 2], "y": [0, 0, 0, 1]}}
    df = T._ti_telemetry(tel)
    assert df["Distance"].is_monotonic_increasing and df["Distance"].iloc[0] == 0
    assert df["Throttle"].max() <= 100 and set(df["Brake"]) <= {0.0, 100.0}


@pytest.mark.skipif(not __import__("os").environ.get("F1LAB_NETWORK"), reason="set F1LAB_NETWORK=1 to run")
def test_tracinginsights_real_session():
    sys.path.insert(0, str(ROOT / "src"))
    from f1lab import telemetry as T
    sd = T.session_data_from_tracinginsights(2025, 4, "Bahrain Grand Prix", "Qualifying")
    assert sd.drivers["Abbreviation"].iloc[0] == "PIA"
    assert abs(sd.lap("PIA")[1]["LapTime"] - 89.841) < 1e-6
    assert sd.corners is not None and len(sd.laps) >= 18
