import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from f1lab.data import clean_laps, estimate_pit_loss  # noqa: E402
from f1lab.degradation import DegradationModel, evaluate_holdout  # noqa: E402
from f1lab.strategy import RaceConfig, best_strategies, simulate, summarise  # noqa: E402
from f1lab.synthetic import TRUE_FUEL_PER_LAP, TRUE_PARAMS, TRUE_PIT_LOSS, make_synthetic_race  # noqa: E402


def _fit():
    raw, total = make_synthetic_race()
    laps = clean_laps(raw)
    return raw, laps, total, DegradationModel.fit(laps)


def test_cleaning_removes_pit_and_sc_laps():
    raw, laps, _, _ = _fit()
    assert laps["IsGreen"].all() and not laps["IsPitLap"].any()
    assert (laps["LapNumber"] > 1).all()
    assert len(laps) < len(raw)


def test_model_recovers_true_degradation():
    _, _, _, m = _fit()
    t = m.compound_table()
    for comp, (off, lin, quad) in TRUE_PARAMS.items():
        true_loss = lin * 15 + quad * 225
        assert abs(t.loc[comp, "Loss_after_15_laps_s"] - true_loss) < 0.15, comp
        # Pace gap to Medium at a realistic tyre age (age 0 is an extrapolation).
        mo, ml, mq = TRUE_PARAMS["MEDIUM"]
        true_gap8 = (off + lin * 8 + quad * 64) - (mo + ml * 8 + mq * 64)
        fit_gap8 = m.lap_time(comp, [8], 20)[0] - m.lap_time("MEDIUM", [8], 20)[0]
        assert abs(fit_gap8 - true_gap8) < 0.15, comp
    assert abs(m.fuel_effect_per_lap - TRUE_FUEL_PER_LAP) < 0.01


def test_model_beats_baseline_out_of_sample():
    _, laps, _, _ = _fit()
    cv = evaluate_holdout(laps)
    assert cv["model_mae"].mean() < cv["baseline_mae"].mean()


def test_pit_loss_estimate():
    raw, *_ = _fit()
    assert abs(estimate_pit_loss(raw) - TRUE_PIT_LOSS) < 2.0


def test_strategy_simulation_runs_and_is_legal():
    _, laps, total, m = _fit()
    cfg = RaceConfig(total_laps=total, pit_loss=TRUE_PIT_LOSS, max_stint={"SOFT": 25, "MEDIUM": 40, "HARD": 50})
    cands = best_strategies(m, cfg, ["SOFT", "MEDIUM", "HARD"]).head(5)
    assert all(len(set(c)) >= 2 for c in cands["compounds"])
    sims = simulate(m, cfg, cands, n_sims=500)
    s = summarise(sims)
    assert np.isclose(s["win_rate"].sum(), 1.0)
