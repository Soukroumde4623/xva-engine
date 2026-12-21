"""Discount curve and default curve."""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

TREASURY_URL = "https://raw.githubusercontent.com/epogrebnyak/data-ust/master/ust.csv"
TREASURY_COLUMNS = {
    "BC_3MONTH": 0.25,
    "BC_6MONTH": 0.5,
    "BC_1YEAR": 1.0,
    "BC_2YEAR": 2.0,
    "BC_3YEAR": 3.0,
    "BC_5YEAR": 5.0,
    "BC_7YEAR": 7.0,
    "BC_10YEAR": 10.0,
    "BC_20YEAR": 20.0,
    "BC_30YEAR": 30.0,
}


# -----------------------------------------------------------------------------
# Discount curve
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class DiscountCurve:
    """Continuously compounded zero rates, linear between nodes and flat outside."""

    times: np.ndarray
    zeros: np.ndarray

    def discount(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return np.exp(-np.interp(t, self.times, self.zeros) * t)

    def shifted(self, size: float) -> DiscountCurve:
        return DiscountCurve(self.times, self.zeros + size)

    @classmethod
    def from_par_yields(cls, maturities, par_yields) -> DiscountCurve:
        """Bootstrap from semi-annual par yields (US Treasury convention)."""

        t = np.asarray(maturities, dtype=float)
        zeros: list[float] = []

        for i, (maturity, par) in enumerate(zip(t, par_yields, strict=True)):
            if maturity <= 0.5:
                zeros.append(float(np.log1p(par * maturity) / maturity))
                continue

            dates = np.arange(1, round(2 * maturity) + 1) / 2

            def error(z, dates=dates, par=par, known=t[: i + 1]):
                discount = np.exp(-np.interp(dates, known, [*zeros, z]) * dates)
                return par / 2 * discount.sum() + discount[-1] - 1.0

            zeros.append(brentq(error, -0.5, 1.0, xtol=1e-14))

        return cls(t, np.array(zeros))

    @classmethod
    def from_treasury(cls, date: str, cache_dir: str | Path = "data") -> DiscountCurve:
        path = Path(cache_dir) / "ust.csv"

        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(TREASURY_URL, tmp)
            tmp.replace(path)

        row = pd.read_csv(path, index_col="date").loc[date, list(TREASURY_COLUMNS)]

        return cls.from_par_yields(
            list(TREASURY_COLUMNS.values()), row.to_numpy() / 100.0
        )


# -----------------------------------------------------------------------------
# Default curve
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class DefaultCurve:
    """Piecewise-constant hazard rate: hazards[i] applies up to times[i], the last one beyond."""

    times: np.ndarray
    hazards: np.ndarray
    recovery: float = 0.4

    def survival(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        left = np.r_[0.0, self.times[:-1]]
        right = np.r_[self.times[:-1], np.inf]

        # Time spent in each interval of constant hazard rate.
        spent = np.clip(t[..., None], left, right) - left

        return np.exp(-(spent * self.hazards).sum(axis=-1))

    @classmethod
    def from_cds(cls, maturities, spreads, curve: DiscountCurve, recovery: float = 0.4):
        """Bootstrap from CDS spreads: quarterly premiums, accrual paid at mid-period on default."""

        maturities = np.asarray(maturities, dtype=float)
        hazards: list[float] = []

        for i, (maturity, spread) in enumerate(zip(maturities, spreads, strict=True)):

            def value(h, i=i, maturity=maturity, spread=spread):
                trial = cls(maturities[: i + 1], np.array([*hazards, h]), recovery)
                return trial.cds_value(maturity, spread, curve)

            hazards.append(brentq(value, 0.0, 10.0, xtol=1e-14))

        return cls(maturities, np.array(hazards), recovery)

    def cds_value(self, maturity: float, spread: float, curve: DiscountCurve) -> float:
        """Value of protection bought at `spread`, per unit of notional."""

        dates = np.arange(0, round(4 * maturity) + 1) / 4
        survival = self.survival(dates)
        defaults = survival[:-1] - survival[1:]
        middle = curve.discount(0.5 * (dates[1:] + dates[:-1]))

        # Protection leg, then premium leg with accrued interest on default.
        protection = (1.0 - self.recovery) * (middle * defaults).sum()

        premium = (
            0.25
            * (curve.discount(dates[1:]) * survival[1:] + 0.5 * middle * defaults).sum()
        )

        return float(protection - spread * premium)
