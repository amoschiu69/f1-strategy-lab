"""F1 Qualifying Lap Comparison — pick a race and two drivers, see where one lap beat the other.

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
TINT_A, TINT_B = "rgba(37,125,224,0.18)", "rgba(244,114,48,0.20)"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
FIRST_YEAR = 2018
REPO_URL = "https://github.com/amoschiu69/f1-strategy-lab"
PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False}

st.set_page_config(page_title="F1 Qualifying Lap Comparison", page_icon="🏁", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown("""
<style>
  .block-container {padding-top: 2rem; max-width: 1200px;}
  .headline {font-size: 1.35rem; line-height: 1.5; margin: .2rem 0 .6rem 0;}
  .dot {display:inline-block; width:.8em; height:.8em; border-radius:50%; margin-right:.35em; vertical-align:baseline;}
  .muted {color:#666; font-size:.9rem;}
  div[data-testid="stMetricValue"] {font-size: 1.7rem;}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- cached data
@st.cache_data(show_spinner=False, ttl=6 * 3600)
def cached_events(year: int) -> pd.DataFrame:
    return T.list_events(year)


@st.cache_resource(show_spinner=False, max_entries=8)
def cached_session(year: int, rnd: int, event_name: str, name: str) -> T.SessionData:
    return T.get_session_data(year, rnd, name, event_name)


def fmt_lap(s: float) -> str:
    if s is None or not np.isfinite(s):
        return "—"
    m, sec = divmod(s, 60)
    return f"{int(m)}:{sec:06.3f}"


def dot(colour: str) -> str:
    return f"<span class='dot' style='background:{colour}'></span>"


def surname(full: str, fallback: str) -> str:
    parts = str(full or "").split()
    return parts[-1] if parts else fallback


# ---------------------------------------------------------------- URL state (shareable links)
qp = st.query_params
ss = st.session_state
if "init" not in ss:
    ss.init = True
    for key, cast in (("year", int), ("rnd", int), ("sess", str), ("a", str), ("b", str)):
        if key in qp:
            try:
                ss[f"q_{key}"] = cast(qp[key])
            except ValueError:
                pass


# ---------------------------------------------------------------- header
st.title("🏁 F1 Qualifying Lap Comparison")
st.markdown("<div class='muted'>Pick a race and two drivers to see exactly where one qualifying lap "
            "beat the other: corner by corner, on the track map and in the telemetry.</div>",
            unsafe_allow_html=True)
st.write("")

# ---------------------------------------------------------------- race picker
this_year = datetime.now().year
years = list(range(this_year, FIRST_YEAR - 1, -1))
controls = st.container(border=True)
c_year, c_gp, c_sess = controls.columns([1, 3, 2])
year = c_year.selectbox("Season", years, key="year",
                        index=years.index(ss.get("q_year", this_year)) if ss.get("q_year", this_year) in years else 0)

with st.spinner("Loading the calendar…"):
    try:
        events = cached_events(year)
    except Exception as e:
        st.error(f"Couldn't load the {year} calendar. Please refresh the page in a minute. ({e})")
        st.stop()
if events.empty:
    controls.info(f"No qualifying sessions for {year} yet. Pick an earlier season.")
    st.stop()

rounds = events["RoundNumber"].astype(int).tolist()
labels = {int(r.RoundNumber): f"{r.EventName}  ·  Round {int(r.RoundNumber)}" for r in events.itertuples()}
want_rnd = ss.pop("q_rnd", None)
rnd = c_gp.selectbox("Grand Prix", rounds, format_func=labels.get, key="rnd",
                     index=rounds.index(want_rnd) if want_rnd in rounds else len(rounds) - 1)
event = events[events["RoundNumber"] == rnd].iloc[0]
sessions = list(event["Sessions"])
want_sess = ss.pop("q_sess", None)
default_sess = want_sess if want_sess in sessions else ("Qualifying" if "Qualifying" in sessions else sessions[0])
if len(sessions) > 1:
    session_name = c_sess.radio("Session", sessions, index=sessions.index(default_sess), horizontal=True,
                                key="sess", help="Sprint weekends have a separate Sprint Qualifying session.")
else:
    session_name = sessions[0]
    c_sess.text_input("Session", session_name, disabled=True)

with st.spinner(f"Loading lap data for the {year} {event['EventName']}…"):
    try:
        session = cached_session(year, int(rnd), event["EventName"], session_name)
    except T.SessionDataUnavailable as e:
        st.warning(f"**Lap data for the {year} {event['EventName']} {session_name} isn't available yet.** "
                   "It's usually published within an hour of the session ending. "
                   "Try another race, or come back later.")
        with st.expander("Technical details"):
            st.code(str(e))
        if st.button("Try again"):
            cached_session.clear()
            st.rerun()
        st.stop()
    except Exception as e:
        st.error("Something went wrong loading this session. Please try another race.")
        with st.expander("Technical details"):
            st.code(repr(e))
        st.stop()

drivers = session.drivers.copy()
drivers = drivers[drivers["Abbreviation"].isin(session.laps.keys())].reset_index(drop=True)
if len(drivers) < 2:
    st.warning("Fewer than two drivers set a lap time in this session. Please pick another race.")
    st.stop()

info = {r.Abbreviation: r for r in drivers.itertuples()}
codes = drivers["Abbreviation"].tolist()


def drv_label(code: str) -> str:
    r = info[code]
    pos = f"P{int(r.Position)}  " if pd.notna(getattr(r, "Position", np.nan)) else ""
    return f"{pos}{surname(r.FullName, code)}  ({r.TeamName})"


# keep driver choices valid when the race changes; honour shared links
for k, fallback in (("drv_a", codes[0]), ("drv_b", codes[1])):
    q = ss.pop("q_" + k[-1], None)
    if q in codes:
        ss[k] = q
    elif ss.get(k) not in codes:
        ss[k] = fallback


def swap():
    ss.drv_a, ss.drv_b = ss.drv_b, ss.drv_a


d_a, d_swap, d_b = controls.columns([5, 1, 5], vertical_alignment="bottom")
a = d_a.selectbox("Driver A (blue)", codes, format_func=drv_label, key="drv_a")
d_swap.button("⇄ Swap", on_click=swap, help="Swap drivers", width="stretch")
b = d_b.selectbox("Driver B (orange)", codes, format_func=drv_label, key="drv_b")

st.query_params.update({"year": year, "rnd": int(rnd), "sess": session_name, "a": a, "b": b})

if a == b:
    st.info("Pick two different drivers to compare.")
    st.stop()

tel_a, sum_a = session.lap(a)
tel_b, sum_b = session.lap(b)
A, B = info[a], info[b]
na, nb = surname(A.FullName, a), surname(B.FullName, b)

al = T.align(tel_a, tel_b, sum_a["LapTime"], sum_b["LapTime"])
corners = T.corners_on_grid(session.corners, al, tel_a)
zones = T.corner_zones(al, corners)
gap = sum_b["LapTime"] - sum_a["LapTime"]
fast_name, slow_name = (na, nb) if gap >= 0 else (nb, na)

# ---------------------------------------------------------------- summary
st.write("")
st.markdown(f"<div class='headline'>{dot(COL_A if gap >= 0 else COL_B)}<b>{fast_name}</b> beat "
            f"<b>{slow_name}</b> by <b>{abs(gap):.3f}s</b> in {session_name} at the "
            f"{year} {event['EventName']}.</div>", unsafe_allow_html=True)

m1, m2, m3 = st.columns([1, 1, 2])
for col, drv, s, colr, name in ((m1, A, sum_a, COL_A, na), (m2, B, sum_b, COL_B, nb)):
    col.markdown(f"{dot(colr)}**{name}** · {drv.TeamName}", unsafe_allow_html=True)
    col.metric("Fastest lap", fmt_lap(s["LapTime"]),
               None if drv is A else f"{gap:+.3f}s vs {na}", delta_color="inverse")
    tyre = str(s.get("Compound") or "").title()
    life = s.get("TyreLife")
    if tyre and tyre != "Nan":
        col.caption(f"{tyre} tyres" + (f", {int(life)} laps old" if pd.notna(life) else ""))

insights = []
if len(zones):
    za = zones.sort_values("Gain", ascending=False)
    zb = zones.sort_values("Gain")
    if za["Gain"].iloc[0] > 0.005:
        insights.append(f"{dot(COL_A)}**{na}** gained most at **{za['Label'].iloc[0]}** "
                        f"({za['Gain'].iloc[0]:.3f}s)")
    if zb["Gain"].iloc[0] < -0.005:
        insights.append(f"{dot(COL_B)}**{nb}** gained most at **{zb['Label'].iloc[0]}** "
                        f"({-zb['Gain'].iloc[0]:.3f}s)")
    wins_a = int((zones["Gain"] > 0).sum())
    insights.append(f"{na} was quicker through **{wins_a} of {len(zones)}** corners, "
                    f"{nb} through **{len(zones) - wins_a}**")
secs = [(j, sum_b[f"S{j}"] - sum_a[f"S{j}"]) for j in (1, 2, 3)
        if np.isfinite(sum_a[f"S{j}"]) and np.isfinite(sum_b[f"S{j}"])]
if secs:
    j, d = max(secs, key=lambda t: abs(t[1]))
    insights.append(f"Biggest sector difference: **Sector {j}**, {na if d > 0 else nb} by {abs(d):.3f}s")
top_a, top_b = al["SpeedA"].max(), al["SpeedB"].max()
insights.append(f"Top speed: {na} **{top_a:.0f} km/h**, {nb} **{top_b:.0f} km/h**")
m3.markdown("**Key takeaways**")
m3.markdown("\n".join(f"- {x}" for x in insights), unsafe_allow_html=True)

st.write("")
tab_corners, tab_map, tab_tel, tab_data = st.tabs(
    ["📊 Corner by corner", "🗺️ Track map", "📈 Speed & inputs", "📋 Sectors & data"])


def style(fig, height):
    fig.update_layout(height=height, template="plotly_white", margin=dict(l=10, r=10, t=30, b=10),
                      font=dict(color=TEXT), hoverlabel=dict(bgcolor="white"),
                      legend=dict(orientation="h", y=1.08, x=0))
    fig.update_xaxes(tickfont=dict(color=TEXT2, size=11))
    fig.update_yaxes(tickfont=dict(color=TEXT2, size=11), gridcolor=GRID, zeroline=False)
    return fig


# ---------------------------------------------------------------- tab 1: corner by corner
with tab_corners:
    if len(zones):
        st.caption(f"Time each driver gained in each corner (including the straight leading up to it). "
                   f"Bars to the left: {na} gained. Bars to the right: {nb} gained.")
        z = zones.iloc[::-1]
        fig = go.Figure(go.Bar(
            y=z["Label"], x=-z["Gain"], orientation="h",
            marker_color=np.where(z["Gain"] > 0, COL_A, COL_B),
            customdata=np.stack([np.where(z["Gain"] > 0, na, nb), z["Gain"].abs()], axis=-1),
            hovertemplate="%{y}: %{customdata[0]} gained %{customdata[1]:.3f}s<extra></extra>"))
        lim = max(0.05, float(zones["Gain"].abs().max()) * 1.15)
        fig.update_xaxes(range=[-lim, lim], title_text="Time gained (s)", title_font=dict(color=TEXT2, size=12),
                         zeroline=True, zerolinecolor=TEXT2, tickformat=".2f",
                         tickvals=np.linspace(-lim, lim, 5), ticktext=[f"{abs(v):.2f}" for v in np.linspace(-lim, lim, 5)])
        fig.add_annotation(x=-lim, y=1.04, yref="paper", text=f"← {na} faster", showarrow=False,
                           xanchor="left", font=dict(color=COL_A, size=12))
        fig.add_annotation(x=lim, y=1.04, yref="paper", text=f"{nb} faster →", showarrow=False,
                           xanchor="right", font=dict(color=COL_B, size=12))
        st.plotly_chart(style(fig, max(320, 26 * len(z) + 80)), width="stretch", config=PLOT_CONFIG)
    else:
        st.info("Corner positions aren't available for this circuit, so here's the gap along the lap instead.")

    st.markdown("**The gap through the lap**")
    st.caption(f"Above the line, {na} is ahead; below it, {nb} is ahead. "
               "The line ends at the final gap on the timing sheet.")
    g = go.Figure()
    g.add_trace(go.Scatter(x=al["Distance"], y=al["Delta"].clip(lower=0), fill="tozeroy", mode="none",
                           fillcolor=TINT_A, hoverinfo="skip", showlegend=False))
    g.add_trace(go.Scatter(x=al["Distance"], y=al["Delta"].clip(upper=0), fill="tozeroy", mode="none",
                           fillcolor=TINT_B, hoverinfo="skip", showlegend=False))
    g.add_trace(go.Scatter(x=al["Distance"], y=al["Delta"], line=dict(color=TEXT, width=2), showlegend=False,
                           customdata=[T.where(d, corners) for d in al["Distance"]],
                           hovertemplate="%{customdata}<br>gap %{y:+.3f}s<extra></extra>"))
    for _, c in corners.iterrows():
        g.add_vline(x=c["Distance"], line=dict(color=GRID, width=1, dash="dot"))
        g.add_annotation(x=c["Distance"], y=1, yref="paper", text=c["Label"], showarrow=False,
                         font=dict(size=10, color=TEXT2), yanchor="bottom")
    g.update_xaxes(title_text="Distance into the lap (m)", title_font=dict(color=TEXT2, size=12), showgrid=False)
    g.update_yaxes(title_text=f"{na} ahead by (s)", title_font=dict(color=TEXT2, size=12))
    st.plotly_chart(style(g, 300), width="stretch", config=PLOT_CONFIG)

# ---------------------------------------------------------------- tab 2: track map
with tab_map:
    n_mini = st.select_slider("Detail", options=[10, 15, 20, 25, 30, 40, 50], value=25, key="nmini",
                              help="How many equal-length pieces the lap is split into.")
    ms = T.minisectors(al, n_mini)
    x, y = T.rotate(al["XA"], al["YA"], session.rotation)
    tmap = go.Figure()
    tmap.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=GRID, width=14),
                              hoverinfo="skip", showlegend=False))
    for drv, tag, colr in ((na, "A", COL_A), (nb, "B", COL_B)):
        xs, ys, hover = [], [], []
        for _, m in ms[ms["Faster"] == tag].iterrows():
            sel = ((al["Distance"] >= m["Start"]) & (al["Distance"] <= m["End"])).to_numpy()
            txt = f"{T.where((m['Start'] + m['End']) / 2, corners)}: {drv} faster by {m['Gain']:.3f}s"
            xs += list(x[sel]) + [None]
            ys += list(y[sel]) + [None]
            hover += [txt] * int(sel.sum()) + [None]
        n_won = int((ms["Faster"] == tag).sum())
        tmap.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=colr, width=7),
                                  name=f"{drv} faster ({n_won} of {len(ms)} sections)", text=hover,
                                  hovertemplate="%{text}<extra></extra>"))
    if not corners.empty:
        cx, cy = T.rotate(corners["X"], corners["Y"], session.rotation)
        mx, my = np.nanmean(x), np.nanmean(y)
        span = max(np.nanmax(x) - np.nanmin(x), np.nanmax(y) - np.nanmin(y))
        vx, vy = cx - mx, cy - my
        norm = np.hypot(vx, vy).clip(min=1e-9)
        tmap.add_trace(go.Scatter(x=cx + vx / norm * span * 0.05, y=cy + vy / norm * span * 0.05, mode="text",
                                  text=corners["Label"], hoverinfo="skip", showlegend=False,
                                  textfont=dict(size=11, color=TEXT2)))
    tmap.add_trace(go.Scatter(x=[x[0]], y=[y[0]], mode="markers+text", text=["Start / finish"],
                              textposition="top center", hoverinfo="skip", showlegend=False,
                              marker=dict(color=TEXT, size=10, symbol="line-ns", line=dict(width=3, color=TEXT)),
                              textfont=dict(size=11, color=TEXT)))
    tmap.update_xaxes(visible=False)
    tmap.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    st.caption("Each section of track is coloured by the driver who was faster there. "
               "Hover over the track for the time difference.")
    st.plotly_chart(style(tmap, 560), width="stretch", config=PLOT_CONFIG)

# ---------------------------------------------------------------- tab 3: telemetry
with tab_tel:
    st.caption("What each driver was doing at every point of the lap. Hover to compare both at the same spot. "
               "Where the lines split, one driver braked later, carried more speed or got on the throttle earlier.")
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        row_heights=[0.46, 0.2, 0.14, 0.2],
                        subplot_titles=("Speed (km/h)", "Throttle (%)", "Brake", "Gear"))
    km = al["Distance"]
    for tag, name, colr in (("A", na, COL_A), ("B", nb, COL_B)):
        common = dict(line=dict(color=colr, width=2), legendgroup=name)
        fig.add_trace(go.Scatter(x=km, y=al[f"Speed{tag}"], name=name, **common,
                                 hovertemplate="%{y:.0f} km/h"), 1, 1)
        fig.add_trace(go.Scatter(x=km, y=al[f"Throttle{tag}"], name=name, showlegend=False, **common,
                                 hovertemplate="%{y:.0f}%"), 2, 1)
        fig.add_trace(go.Scatter(x=km, y=(al[f"Brake{tag}"] > 50).astype(int), name=name, showlegend=False,
                                 **common, hovertemplate="%{y}"), 3, 1)
        fig.add_trace(go.Scatter(x=km, y=al[f"Gear{tag}"], name=name, showlegend=False,
                                 line=dict(color=colr, width=2, shape="hv"), legendgroup=name,
                                 hovertemplate="gear %{y:.0f}"), 4, 1)
    for _, c in corners.iterrows():
        fig.add_vline(x=c["Distance"], line=dict(color=GRID, width=1, dash="dot"), row=1, col=1)
        fig.add_annotation(x=c["Distance"], y=1, yref="y domain", text=c["Label"], showarrow=False,
                           font=dict(size=10, color=TEXT2), yanchor="bottom")
    fig.update_yaxes(tickvals=[0, 1], ticktext=["off", "on"], range=[-0.15, 1.15], row=3, col=1)
    fig.update_xaxes(showgrid=False)
    fig.update_xaxes(title_text="Distance into the lap (m)", row=4, col=1, title_font=dict(color=TEXT2, size=12))
    style(fig, 760)
    fig.update_layout(hovermode="x unified", margin=dict(t=50))
    fig.update_annotations(font=dict(size=12, color=TEXT2), x=0, xanchor="left", selector=dict(xref="paper"))
    st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)

# ---------------------------------------------------------------- tab 4: sectors & data
with tab_data:
    rows = []
    for j in (1, 2, 3):
        sa, sb = sum_a[f"S{j}"], sum_b[f"S{j}"]
        diff = sb - sa if np.isfinite(sa) and np.isfinite(sb) else np.nan
        rows.append({"Sector": f"Sector {j}", na: f"{sa:.3f}" if np.isfinite(sa) else "—",
                     nb: f"{sb:.3f}" if np.isfinite(sb) else "—",
                     "Faster": "—" if not np.isfinite(diff) else
                     ("Same" if abs(diff) < 0.0005 else f"{na if diff > 0 else nb} by {abs(diff):.3f}s")})
    rows.append({"Sector": "Full lap", na: fmt_lap(sum_a["LapTime"]), nb: fmt_lap(sum_b["LapTime"]),
                 "Faster": f"{fast_name} by {abs(gap):.3f}s"})
    st.markdown("**Sector times**")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.markdown("**Download**")
    st.caption("Both laps lined up by distance: speed, throttle, brake, gear, position and the running gap.")
    out = al.rename(columns=lambda c: c[:-1] + f"_{a}" if c.endswith("A") else
                    (c[:-1] + f"_{b}" if c.endswith("B") else c)).rename(columns={"Delta": f"Gap_{b}_minus_{a}_s"})
    st.download_button("⬇️ Download telemetry (CSV)", out.to_csv(index=False),
                       file_name=f"{year}_{event['EventName'].replace(' ', '_')}_{a}_vs_{b}.csv",
                       mime="text/csv")

# ---------------------------------------------------------------- footer
st.divider()
f1, f2 = st.columns([3, 2])
f1.caption("🔗 **Share this comparison:** the page address updates as you choose, so you can copy it "
           "from your browser's address bar.")
with f2.expander("About this site"):
    st.markdown(
        f"Compares two drivers' fastest counted qualifying laps. Laps are lined up by distance and "
        f"scaled to the official lap times, so the final gap matches the timing sheet. Telemetry is "
        f"sampled about 4 times a second, so small details are approximate.\n\n"
        f"**Data:** [TracingInsights](https://github.com/TracingInsights) public F1 data (Apache-2.0), "
        f"with FastF1 as a backup. Unofficial; not affiliated with Formula 1.\n\n"
        f"**Built by Amos Chiu** · [Source code on GitHub]({REPO_URL})")
