"""Optional: save qualifying telemetry into the repo (data/laps/) so the app
loads those sessions instantly instead of downloading them.

Data comes from TracingInsights' public GitHub data (or FastF1 with an F1TV
login). The app works without this; it's only a speed-up.

Examples
--------
    python scripts/build_lap_data.py --year 2025                # every quali session of 2025
    python scripts/build_lap_data.py --year 2025 --gp Bahrain   # one Grand Prix
    python scripts/build_lap_data.py --year 2025 --overwrite    # re-download existing files

Already-saved sessions are skipped, so you can stop it and run it again later.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from f1lab import telemetry as T  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--gp", help="only events whose name contains this text, e.g. Bahrain")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--cache", default=str(ROOT / "data" / "fastf1_cache"))
    a = ap.parse_args(argv)

    try:
        events = T._live_events(a.year)
    except Exception:
        events = T._ti_events(a.year)
    if a.gp:
        events = events[events["EventName"].str.contains(a.gp, case=False)
                        | events["Location"].astype(str).str.contains(a.gp, case=False)]
    if events.empty:
        print("No matching completed events.")
        return

    jobs = [(int(e.RoundNumber), e.EventName, s) for e in events.itertuples() for s in e.Sessions]
    print(f"{len(jobs)} session(s) to check for {a.year}.")
    done = failed = skipped = 0
    for rnd, name, sess in jobs:
        pq, _ = T._paths(a.year, rnd, sess)
        label = f"Rd {rnd:>2} {name} — {sess}"
        if pq.exists() and not a.overwrite:
            print(f"  skip   {label} (already saved)")
            skipped += 1
            continue
        t0 = time.time()
        try:
            sd = T.get_session_data(a.year, rnd, sess, event_name=name)
            if len(sd.laps) < 2:
                raise T.SessionDataUnavailable("fewer than two drivers with a lap")
            path = T.save_session_data(sd)
            kb = path.stat().st_size / 1024
            print(f"  saved  {label}: {len(sd.laps)} drivers, {kb:.0f} KB ({time.time() - t0:.0f}s)")
            done += 1
        except Exception as e:
            print(f"  FAILED {label}: {e}")
            failed += 1
    print(f"\nDone: {done} saved, {skipped} skipped, {failed} failed.")
    if done:
        print("Next: git add data/laps && git commit -m 'Add saved lap data' && git push")


if __name__ == "__main__":
    main()
