"""Interest rate swaps and their value on simulated paths (single curve)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .curves import DiscountCurve
from .hullwhite import HullWhite


@dataclass(frozen=True)
class Swap:
    """Spot-starting swap: semi-annual fixed leg, quarterly floating leg."""

    notional: float
    fixed_rate: float
    maturity: float
    pay_fixed: bool = True

    @property
    def fixed_dates(self) -> np.ndarray:
        return np.arange(1, round(2 * self.maturity) + 1) / 2

    @property
    def float_dates(self) -> np.ndarray:
        return np.arange(1, round(4 * self.maturity) + 1) / 4


def par_rate(curve: DiscountCurve, maturity: float) -> float:
    dates = Swap(1.0, 0.0, maturity).fixed_dates
    return float((1.0 - curve.discount(maturity)) / (0.5 * curve.discount(dates).sum()))


def swap_values(
    swap: Swap, model: HullWhite, times: np.ndarray, factors: np.ndarray
) -> np.ndarray:
    """Value on every path and date, after any payment due on that date.

    The floating coupon in progress was fixed at the last reset date, so `times` must
    contain the quarterly reset dates.
    """

    values = np.zeros(factors.shape)
    index = {round(float(t), 9): k for k, t in enumerate(times)}

    for k, t in enumerate(times):
        if t > swap.maturity - 1e-9:
            continue

        # Remaining fixed payments, and the next floating payment.
        fixed = swap.fixed_dates[swap.fixed_dates > t + 1e-9]
        payment = swap.float_dates[swap.float_dates > t + 1e-9][0]
        reset = round(float(payment - 0.25), 9)
        bonds = model.bond(t, np.r_[fixed, payment], factors[:, k])
        # 1 + accrued floating coupon = 1 / P(reset, payment)
        growth = 1.0 / model.bond(reset, payment, factors[:, index[reset]])[:, 0]
        floating = growth * bonds[:, -1] - bonds[:, -2]

        # Payer swap: receive floating, pay fixed.
        payer = floating - 0.5 * swap.fixed_rate * bonds[:, :-1].sum(axis=1)
        values[:, k] = swap.notional * (payer if swap.pay_fixed else -payer)

    return values
