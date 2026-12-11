"""Tyre degradation model.

Lap time is decomposed into:

    lap_time = driver pace
             + compound offset
             + compound-specific degradation (linear + quadratic in tyre age)
             + fuel / track-evolution effect (linear in lap number)
             + noise

The fuel effect is identifiable from a single race because tyre age resets at
every stop while lap number keeps rising. Fitted with OLS + driver fixed
effects and cluster-robust errors (laps from one driver are not independent).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

FORMULA = (
    "LapTimeSeconds ~ C(Driver) + C(Compound, Treatment('MEDIUM'))"
    " + C(Compound):TyreLife + C(Compound):I(TyreLife**2) + LapNumber"
)


@dataclass
class DegradationModel:
    result: object
    compounds: list[str]
    reference_driver: str

    # ---- fitting -------------------------------------------------------
    @classmethod
    def fit(cls, laps: pd.DataFrame, robust: bool = True, k: float = 3.0) -> "DegradationModel":
        """Fit by OLS. With robust=True, laps whose residual is more than k robust
        SDs from the fit (traffic, small errors that survived cleaning) are
        dropped and the model is refitted once."""
        compounds = sorted(laps["Compound"].unique())
        if "MEDIUM" not in compounds:
            raise ValueError("Model uses MEDIUM as the reference compound; none found.")

        def _ols(df):
            return smf.ols(FORMULA, data=df).fit(
                cov_type="cluster", cov_kwds={"groups": pd.factorize(df["Driver"])[0]})

        res = _ols(laps)
        if robust:
            r = res.resid
            mad = 1.4826 * np.median(np.abs(r - np.median(r)))
            keep = np.abs(r - np.median(r)) <= k * mad
            res = _ols(laps[keep.values])
        ref = laps.groupby("Driver")["LapTimeSeconds"].median().idxmin()
        return cls(res, compounds, ref)

    # ---- interpretation -----------------------------------------------
    def _p(self, name: str) -> float:
        return float(self.result.params.get(name, 0.0))

    def compound_table(self) -> pd.DataFrame:
        if getattr(self, "_table", None) is not None:
            return self._table
        rows = []
        for c in self.compounds:
            off = 0.0 if c == "MEDIUM" else self._p(f"C(Compound, Treatment('MEDIUM'))[T.{c}]")
            lin = self._p(f"C(Compound)[{c}]:TyreLife")
            quad = self._p(f"C(Compound)[{c}]:I(TyreLife ** 2)")
            rows.append(dict(Compound=c, OffsetVsMedium_s=off, LinearDeg_s_per_lap=lin,
                             QuadDeg_s_per_lap2=quad,
                             Loss_after_15_laps_s=lin * 15 + quad * 225))
        self._table = pd.DataFrame(rows).set_index("Compound")
        return self._table

    @property
    def fuel_effect_per_lap(self) -> float:
        return self._p("LapNumber")

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.result.predict(df))

    def lap_time(self, compound: str, tyre_age, lap_number, driver: str | None = None) -> np.ndarray:
        """Predicted lap time for a driver (default: fastest driver)."""
        # Computed straight from the coefficients: fast enough for strategy search.
        a = np.atleast_1d(np.asarray(tyre_age, dtype=float))
        lap = np.broadcast_to(np.asarray(lap_number, dtype=float), a.shape)
        drv = driver or self.reference_driver
        c = self.compound_table().loc[compound]
        base = self._p("Intercept") + self._p(f"C(Driver)[T.{drv}]")
        return (base + c["OffsetVsMedium_s"] + c["LinearDeg_s_per_lap"] * a
                + c["QuadDeg_s_per_lap2"] * a ** 2 + self.fuel_effect_per_lap * lap)

    @property
    def residual_sd(self) -> float:
        return float(np.sqrt(self.result.scale))


def evaluate_holdout(laps: pd.DataFrame, n_folds: int = 5, seed: int = 0) -> pd.DataFrame:
    """Stint-grouped cross-validation.

    Whole stints are held out so the model must predict a tyre run it has not
    seen. Compares against a naive baseline (driver median lap time).
    """
    rng = np.random.default_rng(seed)
    key = laps["Driver"] + "_" + laps["Stint"].astype(int).astype(str)
    stints = key.unique()
    folds = dict(zip(stints, rng.integers(0, n_folds, len(stints))))
    fold = key.map(folds)

    out = []
    for k in range(n_folds):
        train, test = laps[fold != k], laps[fold == k]
        test = test[test["Driver"].isin(train["Driver"]) & test["Compound"].isin(train["Compound"])]
        if test.empty:
            continue
        m = DegradationModel.fit(train)
        pred = m.predict(test)
        base = test["Driver"].map(train.groupby("Driver")["LapTimeSeconds"].median())
        y = test["LapTimeSeconds"].values
        out.append(dict(fold=k, n=len(test),
                        model_mae=np.mean(np.abs(y - pred)),
                        baseline_mae=np.mean(np.abs(y - base.values))))
    return pd.DataFrame(out)
