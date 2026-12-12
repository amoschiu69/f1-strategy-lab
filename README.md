# F1 Strategy Lab: Tyre Degradation Modelling & Race Strategy Simulation

**Question:** For a given Grand Prix, how fast does each tyre compound degrade, and which pit strategy minimises expected race time once you account for randomness (safety cars, lap-to-lap noise, and uncertainty in the estimates themselves)?

This is the core question an F1 strategy team answers every race weekend. The project goes from raw official timing data to a statistical model to a Monte Carlo decision tool, then checks the model against what teams actually did.

![Degradation](outputs/synthetic/tyre_degradation.png)
![Strategy](outputs/synthetic/strategy_simulation.png)

*(Charts above come from the built-in synthetic race. Run on a real race to replace them.)*

## 🏁 Qualifying Lap Comparison app

An interactive website: pick a **season, Grand Prix and two drivers** to compare their fastest qualifying laps.

- A plain-English verdict and key takeaways (where each driver gained most, by corner)
- Corner-by-corner time gained chart and the running gap through the lap
- Track map coloured by who was faster in each section
- Speed, throttle, brake and gear traces with corner numbers
- Sector table, CSV download, a swap button, and shareable links (the URL holds the comparison)
- Works on phones: all controls are on the page, not in a sidebar

```bash
streamlit run streamlit_app.py
```
**Data source.** Since October 2026, F1's timing API requires an F1TV login, so the app reads
[TracingInsights](https://github.com/TracingInsights)' free public F1 data on GitHub (2018–present,
Apache-2.0 licence). It falls back to FastF1 if a session isn't there. Optionally, save sessions into the
repo so they load instantly (marked ⚡): `python scripts/build_lap_data.py --year 2025`.

Code: `streamlit_app.py` (page) and `src/f1lab/telemetry.py` (loading, distance alignment, mini-sectors). Seasons from 2018 onward; Sprint Qualifying and Sprint Shootout are included where a weekend had them.

---

## Pipeline

| Stage | File | What it does |
|---|---|---|
| 1. Data | `src/f1lab/data.py` | Downloads lap timing with [FastF1](https://docs.fastf1.dev): compound, tyre age, stint, track status, pit in/out, track temperature. |
| 2. Cleaning | `clean_laps()` | Keeps representative laps only. Drops lap 1, pit in/out laps, Safety Car / VSC / yellow laps, wet tyres, inaccurate timings, and laps >7% slower than the driver's median. |
| 3. Pit loss | `estimate_pit_loss()` | Estimates time lost per stop from the race itself: (in-lap + out-lap) − 2 × the driver's median racing lap. |
| 4. Model | `src/f1lab/degradation.py` | OLS with driver fixed effects and cluster-robust SEs, plus a robust refit (MAD outlier rejection). |
| 5. Validation | `evaluate_holdout()` | Stint-grouped cross-validation: whole tyre stints are held out, and the model is compared against a driver-median baseline. |
| 6. Strategy | `src/f1lab/strategy.py` | Enumerates legal 1- and 2-stop strategies, optimises pit laps, then runs Monte Carlo simulations. |
| 7. Report | `scripts/run_pipeline.py` | CSVs, two charts, and a `summary.md` comparing the optimal strategy with the strategies teams actually ran. |

### The model

```
lap_time = driver_pace + compound_offset
         + deg_linear[compound] · tyre_age + deg_quad[compound] · tyre_age²
         + fuel_effect · lap_number + ε
```

**Why this is identifiable from one race:** fuel burn and tyre wear both make lap time change as the race goes on, so at first they look confounded. Tyre age **resets at every stop** while lap number keeps rising, and that separates the two effects. On the synthetic race (where the truth is known), the model recovers the fuel effect to within 0.001 s/lap and the residual SD to within 0.005 s.

### The simulator

- **Deterministic search:** finds the best pit laps for each compound sequence, using the "must use 2 dry compounds" rule. Maximum stint lengths come from the longest stints observed in the data.
- **Monte Carlo (5,000 races by default):** each simulated race draws three things:
  - lap noise (the model's residual SD)
  - random Safety Cars (a stop under SC costs about half the pit loss)
  - **a fresh set of degradation coefficients from the fitted covariance matrix**, so estimation uncertainty is carried through to the decision
- **Common random numbers:** all strategies face the same draws within a simulated race. Results are reported as *paired* gaps to the best strategy, so shared noise cancels and the bands show real strategic risk.

---

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/run_pipeline.py --synthetic             # offline demo, ~5 s
python scripts/run_pipeline.py --year 2024 --gp Bahrain
python scripts/run_pipeline.py --year 2023 --gp Spain --sims 10000 --sc-prob 0.02
pytest -q                                              # 5 tests, incl. "model recovers known truth"
```

The first real-race run downloads data into `data/fastf1_cache/` (about 1 minute). Later runs load from the cache. Outputs go to `outputs/<year>_<gp>/`.

**Good races to start with:** dry, high-degradation races with a mix of strategies, such as Bahrain, Spain, Hungary, Silverstone and Qatar. Avoid wet races; the model only covers dry compounds.

---

## Suggested project plan (4–6 weeks)

1. **Week 1: EDA.** Pick 3 races. Plot raw lap times per driver, and check how much each cleaning rule removes.
2. **Week 2: Model.** Run the pipeline. Compare degradation across circuits. Does Bahrain chew Softs more than Spain?
3. **Week 3: Validation.** Hold out a full race: fit on 2023 Bahrain and predict 2024 Bahrain. Discuss where it fails.
4. **Week 4: Strategy.** Compare the model's optimal strategy with what the podium actually did. When they differ, explain why: track position, undercut threat, SC timing.
5. **Weeks 5–6: One extension (below) and a write-up.** A blog post or notebook with 3–4 charts is enough.

### Extensions (pick one or two)

- **Track temperature:** add `TrackTemp × TyreLife` interactions. Does degradation rise with temperature? `TrackTemp` is already loaded.
- **Mixed-effects model:** swap driver fixed effects for random effects (`statsmodels.MixedLM`), with random degradation slopes per team.
- **Multi-race pooling:** fit a hierarchical model across a season, with circuit-level degradation drawn from a shared prior (PyMC).
- **Traffic & undercut:** use gaps (`session.laps` + position data) to model the time lost behind a slower car, and simulate undercut/overcut.
- **Fuel-dependent degradation:** heavier cars wear tyres faster. Add a `TyreLife × LapNumber` term. In the current model, compound *order* doesn't matter, only stint lengths do, and this term would change that.
- **Live dashboard:** a Streamlit app where you choose a race and drag pit-stop sliders.

### Known limitations (say these out loud in interviews)

- Cleaning removes traffic laps, so the model describes *clean-air* pace.
- Safety Cars are modelled as random and independent of track; real SC rates vary by circuit. Set them with `--sc-prob`, or estimate them from several seasons of data.
- The pit loss is a single median. Pit lane length differs by circuit, but this is estimated per race, so it is partly handled.
- No race interaction: one car racing against the clock, not against rivals.

---

## Project structure

```
f1-strategy-lab/
├── streamlit_app.py     # qualifying lap comparison website
├── src/f1lab/
│   ├── telemetry.py     # lap telemetry: live/saved loading, alignment, mini-sectors
├── scripts/build_lap_data.py  # saves qualifying telemetry into data/laps/ for the website
│   ├── data.py          # FastF1 loading, cleaning, pit-loss estimate
│   ├── degradation.py   # regression model + stint-grouped CV
│   ├── strategy.py      # strategy search + Monte Carlo
│   └── synthetic.py     # simulated race with known ground truth
├── scripts/run_pipeline.py
├── tests/test_pipeline.py
├── outputs/             # generated results
└── requirements.txt
```

Data: FastF1 (unofficial F1 timing client) and TracingInsights public F1 data (Apache-2.0). Not affiliated with Formula 1.
