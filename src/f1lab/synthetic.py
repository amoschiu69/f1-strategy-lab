"""Synthetic race generator with known ground truth.

Used for offline demos and for tests: because we choose the true degradation
rates, we can check that the model recovers them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRUE_PARAMS = {
    # compound: (offset vs MEDIUM at new tyre [s], linear deg [s/lap], quadratic deg [s/lap^2])
    "SOFT": (-0.60, 0.085, 0.0020),
    "MEDIUM": (0.00, 0.055, 0.0008),
    "HARD": (0.45, 0.035, 0.0003),
}
TRUE_FUEL_PER_LAP = -0.055  # lap gets faster by ~0.055 s per lap of fuel burned
TRUE_PIT_LOSS = 21.5


def make_synthetic_race(total_laps: int = 57, n_drivers: int = 20, base: float = 92.0,
                        seed: int = 7) -> tuple[pd.DataFrame, int]:
    rng = np.random.default_rng(seed)
    plans = [
        [("MEDIUM", 20), ("HARD", 37)],
        [("SOFT", 14), ("HARD", 43)],
        [("MEDIUM", 24), ("HARD", 33)],
        [("SOFT", 12), ("MEDIUM", 22), ("MEDIUM", 23)],
        [("HARD", 30), ("MEDIUM", 27)],
        [("SOFT", 16), ("MEDIUM", 20), ("SOFT", 21)],
    ]
    sc_laps = set(range(31, 35))  # a safety car period
    rows = []
    for d in range(n_drivers):
        drv = f"D{d + 1:02d}"
        pace = rng.normal(0, 0.6)
        plan = plans[d % len(plans)]
        lap = 1
        for stint_no, (comp, length) in enumerate(plan, start=1):
            off, lin, quad = TRUE_PARAMS[comp]
            for age in range(1, length + 1):
                if lap > total_laps:
                    break
                t = (base + pace + off + lin * age + quad * age ** 2
                     + TRUE_FUEL_PER_LAP * lap + rng.normal(0, 0.25))
                is_out = age == 1 and stint_no > 1
                is_in = age == length and stint_no < len(plan)
                if is_in or is_out:
                    t += TRUE_PIT_LOSS / 2
                green = lap not in sc_laps
                if not green:
                    t += 25
                if lap == 1:
                    t += 6
                if rng.random() < 0.03:  # traffic / mistake
                    t += rng.uniform(1.5, 5)
                rows.append(dict(Driver=drv, Team=f"T{d // 2 + 1}", LapNumber=float(lap),
                                 Stint=float(stint_no), Compound=comp, TyreLife=float(age),
                                 LapTimeSeconds=t, IsPitLap=is_in or is_out, IsGreen=green,
                                 IsAccurate=True, TrackTemp=38 + 4 * np.sin(lap / 20)))
                lap += 1
    return pd.DataFrame(rows), total_laps
