"""Monte Carlo race strategy simulator.

Given the fitted degradation model and pit loss, it:
  1. enumerates legal 1- and 2-stop strategies (must use >= 2 dry compounds),
  2. finds the best pit laps for each compound sequence deterministically,
  3. simulates every candidate many times with random lap noise, random
     safety cars (a stop under SC costs roughly half the time) and uncertainty
     in the fitted degradation parameters.

All strategies share the same random draws in each simulation (common random
numbers), so differences between strategies are not noise from the draws.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .degradation import DegradationModel


@dataclass
class RaceConfig:
    total_laps: int
    pit_loss: float
    max_stint: dict[str, int]          # longest sensible stint per compound
    sc_prob_per_lap: float = 0.012      # ~0.5-0.7 SCs per race on average
    sc_length: int = 4
    sc_pit_discount: float = 0.5        # fraction of pit loss saved when stopping under SC
    min_stint: int = 6


def _stint_times(model: DegradationModel, compound: str, start_lap: int, length: int) -> np.ndarray:
    ages = np.arange(1, length + 1)
    laps = np.arange(start_lap, start_lap + length)
    return model.lap_time(compound, ages, laps)


def deterministic_time(model, cfg: RaceConfig, seq: tuple[str, ...], stops: tuple[int, ...]) -> float:
    bounds = (0, *stops, cfg.total_laps)
    t = 0.0
    for comp, a, b in zip(seq, bounds[:-1], bounds[1:]):
        t += _stint_times(model, comp, a + 1, b - a).sum()
    return t + cfg.pit_loss * len(stops)


def _legal(cfg: RaceConfig, seq, stops) -> bool:
    bounds = (0, *stops, cfg.total_laps)
    for comp, a, b in zip(seq, bounds[:-1], bounds[1:]):
        if not (cfg.min_stint <= b - a <= cfg.max_stint.get(comp, cfg.total_laps)):
            return False
    return len(set(seq)) >= 2


def best_strategies(model: DegradationModel, cfg: RaceConfig, compounds: list[str],
                    max_stops: int = 2) -> pd.DataFrame:
    """Best pit laps for each compound sequence, ranked by expected race time."""
    rows = []
    L = cfg.total_laps
    for n_stops in range(1, max_stops + 1):
        for seq in itertools.product(compounds, repeat=n_stops + 1):
            if len(set(seq)) < 2:
                continue
            best = None
            step = 1 if n_stops == 1 else 2  # coarser grid for 2-stops, then refine
            for stops in itertools.combinations(range(cfg.min_stint, L - cfg.min_stint + 1, step), n_stops):
                if not _legal(cfg, seq, stops):
                    continue
                t = deterministic_time(model, cfg, seq, stops)
                if best is None or t < best[0]:
                    best = (t, stops)
            if best is None:
                continue
            if n_stops > 1:  # local refinement around the coarse optimum
                for delta in itertools.product([-1, 0, 1], repeat=n_stops):
                    stops = tuple(s + d for s, d in zip(best[1], delta))
                    if list(stops) == sorted(set(stops)) and _legal(cfg, seq, stops):
                        t = deterministic_time(model, cfg, seq, stops)
                        if t < best[0]:
                            best = (t, stops)
            rows.append(dict(strategy="-".join(s[0] for s in seq), compounds=seq,
                             stops=best[1], n_stops=n_stops, expected_time=best[0]))
    df = pd.DataFrame(rows).sort_values("expected_time").reset_index(drop=True)
    df["gap_to_best"] = df["expected_time"] - df["expected_time"].iloc[0]
    return df


def _param_names(compound: str) -> tuple[str, str, str]:
    off = f"C(Compound, Treatment('MEDIUM'))[T.{compound}]" if compound != "MEDIUM" else None
    return off, f"C(Compound)[{compound}]:TyreLife", f"C(Compound)[{compound}]:I(TyreLife ** 2)"


def simulate(model: DegradationModel, cfg: RaceConfig, candidates: pd.DataFrame,
             n_sims: int = 5000, seed: int = 42, param_uncertainty: bool = True) -> pd.DataFrame:
    """Race time for each candidate across n_sims random races (rows = sims).

    Three sources of randomness, shared by all strategies within one simulated race:
      * lap-to-lap noise (residual SD of the model),
      * safety cars (random start lap, fixed length; pitting under one is cheaper),
      * degradation-parameter uncertainty: compound offsets, degradation rates and
        the fuel effect are drawn from the fitted coefficient covariance.
    """
    rng = np.random.default_rng(seed)
    L = cfg.total_laps
    sigma = model.residual_sd

    noise = rng.normal(0, sigma, size=(n_sims, L)).sum(axis=1)
    sc_start = rng.random((n_sims, L)) < cfg.sc_prob_per_lap
    under_sc = np.zeros((n_sims, L), dtype=bool)
    for k in range(cfg.sc_length):
        under_sc[:, k:] |= sc_start[:, : L - k]

    # Draw coefficient vectors (one per simulated race).
    params, cov = model.result.params, model.result.cov_params()
    names = ["LapNumber"] + [n for c in model.compounds for n in _param_names(c) if n]
    names = [n for n in names if n in params.index]
    mean = params[names].values
    draws = (rng.multivariate_normal(mean, cov.loc[names, names].values, size=n_sims)
             if param_uncertainty else np.tile(mean, (n_sims, 1)))
    P = pd.DataFrame(draws, columns=names)
    base = model._p("Intercept") + model._p(f"C(Driver)[T.{model.reference_driver}]")

    def stint_time(comp, start_lap, length):
        off_n, lin_n, quad_n = _param_names(comp)
        a = np.arange(1, length + 1, dtype=float)
        laps = np.arange(start_lap, start_lap + length, dtype=float)
        off = P[off_n].values if off_n else 0.0
        return (length * (base + off) + P[lin_n].values * a.sum()
                + P[quad_n].values * (a ** 2).sum() + P["LapNumber"].values * laps.sum())

    results = {}
    for _, row in candidates.iterrows():
        seq, stops = row["compounds"], row["stops"]
        bounds = (0, *stops, L)
        total = noise + sum(stint_time(c, a + 1, b - a) for c, a, b in zip(seq, bounds[:-1], bounds[1:]))
        for s in stops:
            cheap = under_sc[:, s - 1]  # pitting at the end of lap s
            total = total + np.where(cheap, cfg.pit_loss * (1 - cfg.sc_pit_discount), cfg.pit_loss)
        results[row["strategy"] + " " + "/".join(map(str, stops))] = total
    return pd.DataFrame(results)


def summarise(sims: pd.DataFrame) -> pd.DataFrame:
    """Per strategy: mean race time, and the *paired* gap to the best-on-average
    strategy in the same simulated race (shared noise cancels, so the spread
    reflects real risk, e.g. safety-car timing)."""
    ref = sims.mean().idxmin()
    delta = sims.sub(sims[ref], axis=0)
    winner = sims.idxmin(axis=1)
    s = pd.DataFrame({
        "mean_time": sims.mean(),
        "delta_mean": delta.mean(),
        "delta_p10": delta.quantile(0.10),
        "delta_p90": delta.quantile(0.90),
        "p_beats_ref": (delta < 0).mean(),
        "win_rate": winner.value_counts(normalize=True).reindex(sims.columns).fillna(0),
    })
    return s.sort_values("mean_time")
