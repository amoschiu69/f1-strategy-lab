"""End-to-end pipeline: load -> clean -> model degradation -> simulate strategies -> report.

Examples
--------
    python scripts/run_pipeline.py --year 2024 --gp Bahrain
    python scripts/run_pipeline.py --year 2023 --gp "Spain" --sims 10000
    python scripts/run_pipeline.py --synthetic          # offline demo, no download
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from f1lab.data import clean_laps, estimate_pit_loss, load_fastf1_laps  # noqa: E402
from f1lab.degradation import DegradationModel, evaluate_holdout  # noqa: E402
from f1lab.strategy import RaceConfig, best_strategies, simulate, summarise  # noqa: E402
from f1lab.synthetic import make_synthetic_race  # noqa: E402

# Fixed categorical order (validated for colour-vision deficiency); direct labels carry identity.
COMPOUND_COLOURS = {"SOFT": "#257de0", "MEDIUM": "#f47230", "HARD": "#00b894"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_degradation(model: DegradationModel, laps: pd.DataFrame, title: str, path: Path):
    """Driver- and fuel-corrected lap time vs tyre age, with fitted curves."""
    # Remove driver pace and fuel effect so only compound + tyre age remain.
    adj = laps.copy()
    adj["Adjusted"] = (adj["LapTimeSeconds"]
                       - model.predict(adj.assign(TyreLife=0.0))
                       + model.predict(adj.assign(Driver=model.reference_driver, TyreLife=0.0, LapNumber=1.0)))
    medium_new = model.lap_time("MEDIUM", [0], 1)[0]
    adj["Delta"] = adj["Adjusted"] - medium_new

    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    _style(ax)
    for comp in ["SOFT", "MEDIUM", "HARD"]:
        d = adj[adj["Compound"] == comp]
        if d.empty:
            continue
        c = COMPOUND_COLOURS[comp]
        ax.scatter(d["TyreLife"], d["Delta"], s=9, color=c, alpha=0.22, linewidths=0)
        ages = np.arange(1, int(d["TyreLife"].max()) + 1)
        curve = model.lap_time(comp, ages, 1) - medium_new
        ax.plot(ages, curve, color=c, linewidth=2)
        ax.annotate(comp.title(), (ages[-1], curve[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT, fontweight="bold")
    ax.set_xlabel("Tyre age (laps)", color=TEXT2, fontsize=9)
    ax.set_ylabel("Lap time vs new Medium (s)", color=TEXT2, fontsize=9)
    ax.set_title(f"Fuel- and driver-corrected lap time by tyre age — {title}",
                 loc="left", fontsize=11, color=TEXT)
    lo, hi = np.nanpercentile(adj["Delta"], [1, 99])
    ax.set_ylim(lo - 0.3, hi + 0.3)
    ax.set_xlim(left=0, right=ax.get_xlim()[1] * 1.08)
    fig.text(0.01, 0.01, "Dots: green-flag laps, adjusted to the fastest driver at lap 1 fuel. Lines: fitted model.",
             fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def plot_strategies(summary: pd.DataFrame, title: str, path: Path, top: int = 8):
    s = summary.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(s) + 1.4), dpi=150)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    y = np.arange(len(s))
    ax.hlines(y, s["delta_p10"], s["delta_p90"], color="#257de0", linewidth=6, alpha=0.35)
    ax.scatter(s["delta_mean"], y, color="#257de0", s=40, zorder=3,
               edgecolors="white", linewidths=1.5)
    for yi, (_, r) in zip(y, s.iterrows()):
        ax.annotate(f"+{r['delta_mean']:.1f}s", (max(r["delta_p90"], r["delta_mean"]), yi), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=TEXT2)
    ax.set_yticks(y, s.index, fontsize=8.5, color=TEXT)
    ax.axvline(0, color=TEXT2, linewidth=0.8)
    ax.set_xlabel("Race time vs best expected strategy, same simulated race (s)", color=TEXT2, fontsize=9)
    ax.set_title(f"Simulated race time by strategy — {title}", loc="left", fontsize=11, color=TEXT)
    ax.set_xlim(right=ax.get_xlim()[1] * 1.2)
    fig.text(0.01, 0.01, "Dot: mean gap. Bar: 10th–90th percentile of the gap across simulated races (lap noise, safety cars, degradation-estimate uncertainty).",
             fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--gp", default="Bahrain", help="Grand Prix name or round number")
    ap.add_argument("--synthetic", action="store_true", help="use a simulated race (no download)")
    ap.add_argument("--sims", type=int, default=5000)
    ap.add_argument("--sc-prob", type=float, default=0.012, help="safety car probability per lap")
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    a = ap.parse_args(argv)

    if a.synthetic:
        raw, total_laps = make_synthetic_race()
        title, slug = "Synthetic race", "synthetic"
    else:
        gp = int(a.gp) if str(a.gp).isdigit() else a.gp
        raw, total_laps = load_fastf1_laps(a.year, gp)
        title = f"{a.year} {a.gp} GP"
        slug = f"{a.year}_{str(a.gp).lower().replace(' ', '_')}"
    out = Path(a.out) / slug
    out.mkdir(parents=True, exist_ok=True)

    laps = clean_laps(raw)
    print(f"[data] {len(raw)} raw laps -> {len(laps)} clean racing laps, {laps['Driver'].nunique()} drivers")

    model = DegradationModel.fit(laps)
    table = model.compound_table()
    print(f"[model] R^2 = {model.result.rsquared:.3f}, residual SD = {model.residual_sd:.3f}s, "
          f"fuel/track effect = {model.fuel_effect_per_lap:+.3f}s per lap")
    print(table.round(4).to_string())

    cv = evaluate_holdout(laps)
    print(f"[validation] held-out stint MAE: model {cv['model_mae'].mean():.3f}s "
          f"vs driver-median baseline {cv['baseline_mae'].mean():.3f}s")

    pit_loss = estimate_pit_loss(raw)
    max_stint = (laps.groupby("Compound")["TyreLife"].max() * 1.1).round().astype(int).to_dict()
    cfg = RaceConfig(total_laps=total_laps, pit_loss=pit_loss, max_stint=max_stint, sc_prob_per_lap=a.sc_prob)
    print(f"[strategy] pit loss ≈ {pit_loss:.1f}s, max stint lengths {max_stint}")

    cands = best_strategies(model, cfg, sorted(laps["Compound"].unique())).head(10)
    sims = simulate(model, cfg, cands, n_sims=a.sims)
    summary = summarise(sims)
    print(summary.head(8).round(2).to_string())

    # What did teams actually do? (compound sequence per finisher)
    actual = (raw.sort_values("LapNumber").groupby(["Driver", "Stint"])["Compound"].first()
              .groupby("Driver").agg(lambda s: "-".join(c[0] for c in s)))

    table.to_csv(out / "degradation_by_compound.csv")
    cv.to_csv(out / "cross_validation.csv", index=False)
    summary.to_csv(out / "strategy_simulation.csv")
    actual.value_counts().rename("drivers").to_csv(out / "actual_strategies.csv")
    plot_degradation(model, laps, title, out / "tyre_degradation.png")
    plot_strategies(summary, title, out / "strategy_simulation.png")

    best = summary.index[0]
    (out / "summary.md").write_text(f"""# {title}: strategy summary

- Clean racing laps modelled: {len(laps)} ({laps['Driver'].nunique()} drivers)
- Model fit: R² {model.result.rsquared:.3f}, residual SD {model.residual_sd:.3f}s
- Held-out stint MAE: **{cv['model_mae'].mean():.3f}s** (baseline {cv['baseline_mae'].mean():.3f}s)
- Fuel + track evolution: {model.fuel_effect_per_lap:+.3f}s per lap
- Estimated pit loss: {pit_loss:.1f}s

## Degradation by compound
{table.round(4).to_markdown()}

## Strategy simulation ({a.sims:,} races, SC probability {a.sc_prob:.3f}/lap)
{summary.head(8).round(2).to_markdown()}

**Model-preferred strategy:** `{best}`

## Strategies actually used
{actual.value_counts().rename('drivers').to_markdown()}
""")
    print(f"[done] outputs written to {out}")


if __name__ == "__main__":
    main()
