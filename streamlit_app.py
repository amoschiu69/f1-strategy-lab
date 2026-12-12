"""F1 Qualifying Lap Comparison — pick a season, a Grand Prix and two drivers.

Run locally:   streamlit run streamlit_app.py
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from f1lab import telemetry as T  # noqa: E402

# Two fixed, colour-vision-checked colours (team colours clash for teammates).
COL_A, COL_B = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
FIRST_YEAR = 2018  # FastF1 telemetry coverage starts here

st.set_page_config(page_title="F1 Qualifying Lap Comparison", page_icon="🏁", layout="wide")


# ---------------------------------------------------------------- cached data
@st.cache_data(show_spinner=False, ttl=6 * 3600)
def cached_events(year: int) -> pd.DataFrame:
    return T.list_events(year)


@st.cache_resource(show_spinner=False, max_entries=6)
def cached_session(year: int, rnd: int, name: str):
    return T.load_session(year, rnd, name)


@st.cache_data(show_spinner=False, max_entries=64)
def cached_lap(year: int, rnd: int, name: str, driver: str):
    s = cached_session(year, rnd, name)
    lap = T.fastest_lap(s, driver)
    if lap is None:
        return None, None
    return T.lap_telemetry(lap), T.lap_summary(lap)


def fmt_lap(s: float) -> str:
    if not np.isfinite(s):
        return "—"
    m, sec = divmod(s, 60)
    return f"{int(m)}:{sec:06.3f}"


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🏁 Lap Comparison")
this_year = datetime.now().year
year = st.sidebar.selectbox("Season", list(range(this_year, FIRST_YEAR - 1, -1)))

try:
    events = cached_events(year)
except Exception as e:  # network / schedule errors
    st.error(f"Couldn't load the {year} calendar: {e}")
    st.stop()
if events.empty:
    st.info(f"No completed qualifying sessions for {year} yet. Pick an earlier season.")
    st.stop()

ev_label = events["EventName"] + " (Rd " + events["RoundNumber"].astype(str) + ")"
ev_idx = st.sidebar.selectbox("Grand Prix", range(len(events)), format_func=lambda i: ev_label.iloc[i],
                              index=len(events) - 1)
event = events.iloc[ev_idx]
sessions = event["Sessions"]
session_name = sessions[0] if len(sessions) == 1 else st.sidebar.radio(
    "Session", sessions, index=sessions.index("Qualifying") if "Qualifying" in sessions else 0)

with st.spinner(f"Loading {year} {event['EventName']} {session_name}… "
                "(first load of a session takes ~30–60 s, then it's cached)"):
    try:
        session = cached_session(year, int(event["RoundNumber"]), session_name)
        drivers = T.drivers_in_session(session)
    except T.SessionDataUnavailable as e:
        st.warning(f"**{year} {event['EventName']} {session_name}:** {e}")
        if st.button("Try again"):
            st.rerun()
        st.stop()
    except Exception as e:
        st.error(f"Couldn't load this session: {e}")
        st.stop()

if len(drivers) < 2:
    st.warning("Not enough drivers with data in this session.")
    st.stop()

def drv_label(i):
    r = drivers.iloc[i]
    pos = f"P{int(r['Position'])} " if "Position" in r and pd.notna(r["Position"]) else ""
    return f"{pos}{r['Abbreviation']} — {r.get('FullName', '')} ({r.get('TeamName', '')})"

ia = st.sidebar.selectbox("Driver A", range(len(drivers)), format_func=drv_label, index=0)
ib = st.sidebar.selectbox("Driver B", range(len(drivers)), format_func=drv_label, index=1)
n_mini = st.sidebar.slider("Mini-sectors on track map", 10, 50, 25, step=5)
st.sidebar.caption("Data: FastF1 (unofficial F1 timing). Not affiliated with Formula 1.")

A, B = drivers.iloc[ia], drivers.iloc[ib]
a, b = A["Abbreviation"], B["Abbreviation"]
if a == b:
    st.warning("Pick two different drivers.")
    st.stop()

args = (year, int(event["RoundNumber"]), session_name)
try:
    tel_a, sum_a = cached_lap(*args, a)
    tel_b, sum_b = cached_lap(*args, b)
except Exception as e:
    st.error(f"Couldn't read the lap data for {a} or {b}: {e}")
    st.stop()
missing = [d for d, t in ((a, tel_a), (b, tel_b)) if t is None]
if missing:
    st.warning(f"No counted lap time for {', '.join(missing)} in this session. Pick another driver.")
    st.stop()

al = T.align(tel_a, tel_b, sum_a["LapTime"], sum_b["LapTime"])
ms = T.minisectors(al, n_mini)
try:
    circuit = session.get_circuit_info()
except Exception:
    circuit = None
corners = T.corners_on_grid(circuit, al, tel_a)

# ---------------------------------------------------------------- header
gap = sum_b["LapTime"] - sum_a["LapTime"]
faster, slower = (a, b) if gap >= 0 else (b, a)
st.title(f"{a} vs {b} — {year} {event['EventName']}")
st.caption(f"Fastest counted lap of each driver in {session_name}. "
           f"{faster} was **{abs(gap):.3f}s** quicker than {slower}.")

c1, c2, c3 = st.columns([1, 1, 2])
for col, drv, s, colr in ((c1, A, sum_a, COL_A), (c2, B, sum_b, COL_B)):
    col.markdown(f"<span style='color:{colr};font-size:1.4em'>●</span> "
                 f"**{drv['Abbreviation']}** · {drv.get('TeamName', '')}", unsafe_allow_html=True)
    col.metric("Lap time", fmt_lap(s["LapTime"]),
               None if drv is A else f"{gap:+.3f}s vs {a}", delta_color="inverse")
    tyre = f"{str(s['Compound']).title()}" + (f", {int(s['TyreLife'])} laps old" if pd.notna(s["TyreLife"]) else "")
    col.caption(f"Tyre: {tyre}")

sec = pd.DataFrame({
    "Sector": ["S1", "S2", "S3"],
    a: [sum_a[k] for k in ("S1", "S2", "S3")],
    b: [sum_b[k] for k in ("S1", "S2", "S3")],
})
sec["Gap"] = sec[b] - sec[a]
sec["Faster"] = np.where(sec["Gap"] > 0, a, np.where(sec["Gap"] < 0, b, "="))
c3.markdown("**Sector times (s)**")
c3.dataframe(sec.style.format({a: "{:.3f}", b: "{:.3f}", "Gap": "{:+.3f}"}, na_rep="—"),
             hide_index=True, use_container_width=True)


# ---------------------------------------------------------------- telemetry
st.subheader("Telemetry along the lap")
fig = make_subplots(rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.025,
                    row_heights=[0.18, 0.38, 0.16, 0.12, 0.16],
                    subplot_titles=(f"Gap: {b} to {a} (s, above 0 = {b} behind)", "Speed (km/h)",
                                    "Throttle (%)", "Brake", "Gear"))
km = al["Distance"]
fig.add_trace(go.Scatter(x=km, y=al["Delta"], name="Gap", line=dict(color=TEXT, width=2),
                         hovertemplate="%{y:+.3f}s<extra>gap</extra>", showlegend=False), 1, 1)
fig.add_hline(y=0, line=dict(color=TEXT2, width=1), row=1, col=1)
for tag, drv, colr in (("A", a, COL_A), ("B", b, COL_B)):
    common = dict(line=dict(color=colr, width=2), legendgroup=drv)
    fig.add_trace(go.Scatter(x=km, y=al[f"Speed{tag}"], name=drv, **common,
                             hovertemplate="%{y:.0f} km/h"), 2, 1)
    fig.add_trace(go.Scatter(x=km, y=al[f"Throttle{tag}"], name=drv, showlegend=False, **common,
                             hovertemplate="%{y:.0f}%"), 3, 1)
    fig.add_trace(go.Scatter(x=km, y=al[f"Brake{tag}"].round(), name=drv, showlegend=False, **common,
                             hovertemplate="%{y:.0f}"), 4, 1)
    fig.add_trace(go.Scatter(x=km, y=al[f"Gear{tag}"], name=drv, showlegend=False,
                             line=dict(color=colr, width=2, shape="hv"), legendgroup=drv,
                             hovertemplate="gear %{y:.0f}"), 5, 1)
for _, c in corners.iterrows():
    fig.add_vline(x=c["Distance"], line=dict(color=GRID, width=1, dash="dot"), row=2, col=1)
    fig.add_annotation(x=c["Distance"], y=1, yref="y2 domain", text=c["Label"], showarrow=False,
                       font=dict(size=9, color=TEXT2), yanchor="bottom")
fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=TEXT2, size=10))
fig.update_yaxes(tickvals=[0, 100], ticktext=["off", "on"], row=4, col=1)
fig.update_xaxes(showgrid=False, tickfont=dict(color=TEXT2, size=10))
fig.update_xaxes(title_text="Distance from start line (m)", row=5, col=1, title_font=dict(color=TEXT2, size=11))
fig.update_layout(height=820, template="plotly_white", hovermode="x unified",
                  margin=dict(l=10, r=10, t=40, b=10),
                  legend=dict(orientation="h", y=1.04, x=1, xanchor="right"),
                  font=dict(color=TEXT))
fig.update_annotations(font=dict(size=11, color=TEXT2), x=0, xanchor="left",
                       selector=dict(xref="paper"))
st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- track map
st.subheader("Who was faster where")
left, right = st.columns([3, 2])
rot = getattr(circuit, "rotation", 0.0) if circuit is not None else 0.0
x, y = T.rotate(al["XA"], al["YA"], rot)
tmap = go.Figure()
tmap.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=GRID, width=12),
                          hoverinfo="skip", showlegend=False))
for drv, tag, colr in ((a, "A", COL_A), (b, "B", COL_B)):
    xs, ys, hover = [], [], []
    for _, m in ms[ms["Faster"] == tag].iterrows():
        sel = (al["Distance"] >= m["Start"]) & (al["Distance"] <= m["End"])
        xs += list(x[sel]) + [None]
        ys += list(y[sel]) + [None]
        hover += [f"Mini-sector {m['Sector']}: {drv} +{m['Gain']:.3f}s"] * int(sel.sum()) + [None]
    n_won = int((ms["Faster"] == tag).sum())
    tmap.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=colr, width=6),
                              name=f"{drv} faster ({n_won}/{len(ms)})", text=hover,
                              hovertemplate="%{text}<extra></extra>"))
if not corners.empty:
    cx, cy = T.rotate(corners["X"], corners["Y"], rot)
    # nudge labels outward from the track centre so the coloured line doesn't cover them
    mx, my = np.nanmean(x), np.nanmean(y)
    span = max(np.nanmax(x) - np.nanmin(x), np.nanmax(y) - np.nanmin(y))
    vx, vy = cx - mx, cy - my
    norm = np.hypot(vx, vy).clip(min=1e-9)
    cx, cy = cx + vx / norm * span * 0.045, cy + vy / norm * span * 0.045
    tmap.add_trace(go.Scatter(x=cx, y=cy, mode="text", text=corners["Label"], hoverinfo="skip",
                              textfont=dict(size=10, color=TEXT2), showlegend=False))
sx, sy = x[0], y[0]
tmap.add_trace(go.Scatter(x=[sx], y=[sy], mode="markers+text", text=["Start"], textposition="top center",
                          marker=dict(color=TEXT, size=9, symbol="line-ns", line=dict(width=3, color=TEXT)),
                          textfont=dict(size=10, color=TEXT), hoverinfo="skip", showlegend=False))
tmap.update_xaxes(visible=False)
tmap.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
tmap.update_layout(height=520, template="plotly_white", margin=dict(l=0, r=0, t=10, b=0),
                   legend=dict(orientation="h", y=1.02, x=0))
left.plotly_chart(tmap, use_container_width=True)

ms_tab = ms.assign(**{"Faster driver": ms["Faster"].map({"A": a, "B": b})})
biggest = ms_tab.sort_values("Gain", ascending=False).head(5)
right.markdown("**Biggest differences**")
right.dataframe(
    pd.DataFrame({"Mini-sector": biggest["Sector"],
                  "Where (m)": biggest["Start"].round(-1).astype(int).astype(str) + "–"
                               + biggest["End"].round(-1).astype(int).astype(str),
                  "Faster": biggest["Faster driver"],
                  "By (s)": biggest["Gain"].round(3)}),
    hide_index=True, use_container_width=True)
right.markdown(
    f"**Top speed:** {a} {al['SpeedA'].max():.0f} km/h · {b} {al['SpeedB'].max():.0f} km/h  \n"
    f"**Full throttle:** {a} {(al['ThrottleA'] >= 98).mean():.0%} · {b} {(al['ThrottleB'] >= 98).mean():.0%} of the lap  \n"
    f"**Braking:** {a} {(al['BrakeA'] > 50).mean():.0%} · {b} {(al['BrakeB'] > 50).mean():.0%} of the lap")

with st.expander("Data table and download"):
    st.dataframe(al.round(3), use_container_width=True, height=300)
    st.download_button("Download aligned telemetry (CSV)", al.to_csv(index=False),
                       file_name=f"{year}_{event['EventName'].replace(' ', '_')}_{a}_vs_{b}.csv",
                       mime="text/csv")

st.caption("Laps are aligned by distance and scaled to the official lap times, so the gap at the "
           "finish line matches the timing sheet. Telemetry is sampled at about 4–5 Hz, so small "
           "local differences in the gap trace are approximate.")
