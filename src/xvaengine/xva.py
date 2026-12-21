"""Exposure profiles and valuation adjustments.

Signs: every number is a cost to the bank when positive, except DVA and FBA, which are gains.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import brentq

from .curves import DefaultCurve, DiscountCurve
from .hullwhite import HullWhite
from .swaps import Swap, swap_values

MARGIN_PERIOD = 10 / 252


# -----------------------------------------------------------------------------
# Inputs
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Csa:
    """Two-way variation margin with a common threshold and daily calls.

    On default, the last margin received is the one of `margin_period` years earlier.
    """

    threshold: float = 0.0
    margin_period: float = MARGIN_PERIOD


@dataclass(frozen=True)
class Market:
    curve: DiscountCurve
    counterparty: DefaultCurve
    bank: DefaultCurve
    funding_spread: float
    mean_reversion: float = 0.03
    volatility: float = 0.009

    @property
    def model(self) -> HullWhite:
        return HullWhite(self.curve, self.mean_reversion, self.volatility)


# -----------------------------------------------------------------------------
# Exposure
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Exposure:
    times: np.ndarray
    factors: np.ndarray  # Hull-White factor, used for wrong-way risk
    discounts: np.ndarray
    values: np.ndarray  # netting set value after collateral

    @property
    def positive(self) -> np.ndarray:
        return np.maximum(self.values, 0.0)

    @property
    def negative(self) -> np.ndarray:
        return np.maximum(-self.values, 0.0)

    def expected_positive(self) -> np.ndarray:
        return self.positive.mean(axis=0)

    def expected_negative(self) -> np.ndarray:
        return self.negative.mean(axis=0)

    def potential_future(self, level: float = 0.975) -> np.ndarray:
        return np.maximum(np.quantile(self.values, level, axis=0), 0.0)


def simulate_exposure(
    swaps: list[Swap],
    market: Market,
    csa: Csa | None = None,
    netting: bool = True,
    paths: int = 20_000,
    seed: int = 7,
) -> Exposure:
    """Monthly exposure profile of a set of swaps with one counterparty."""

    if csa is not None and not netting:
        raise ValueError("a CSA applies to a netting set")

    horizon = max(s.maturity for s in swaps)
    dates = np.round(np.arange(0, round(12 * horizon) + 1) / 12, 9)
    grid = dates

    if csa is not None:
        lagged = np.round(np.maximum(dates - csa.margin_period, 0.0), 9)

        # The margin held at a date depends on the value one margin period earlier.
        grid = np.unique(np.r_[dates, lagged])

    model = market.model
    factors, discounts = model.simulate(grid, paths, seed)

    # Value of every swap on every path.
    each = [swap_values(s, model, grid, factors) for s in swaps]
    keep = np.searchsorted(grid, dates)

    if netting:
        total = sum(each)
        values = total[:, keep]

        if csa is not None:
            seen = total[:, np.searchsorted(grid, lagged)]
            margin = np.maximum(seen - csa.threshold, 0) - np.maximum(
                -seen - csa.threshold, 0
            )
            values = values - margin

        return Exposure(dates, factors[:, keep], discounts[:, keep], values)

    return _WithoutNetting(
        dates,
        factors[:, keep],
        discounts[:, keep],
        sum(each)[:, keep],
        sum(np.maximum(v, 0.0) for v in each)[:, keep],
        sum(np.maximum(-v, 0.0) for v in each)[:, keep],
    )


@dataclass(frozen=True)
class _WithoutNetting(Exposure):
    gross_positive: np.ndarray
    gross_negative: np.ndarray

    @property
    def positive(self) -> np.ndarray:
        return self.gross_positive

    @property
    def negative(self) -> np.ndarray:
        return self.gross_negative

    def potential_future(self, level: float = 0.975) -> np.ndarray:
        return np.quantile(self.gross_positive, level, axis=0)


# -----------------------------------------------------------------------------
# Valuation adjustments
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Xva:
    cva: float
    dva: float
    fca: float
    fba: float
    cva_error: float  # Monte Carlo standard error

    @property
    def fva(self) -> float:
        return self.fca - self.fba


def _average(values: np.ndarray) -> np.ndarray:
    return 0.5 * (values[..., 1:] + values[..., :-1])


def compute_xva(exposure: Exposure, market: Market) -> Xva:
    """Bilateral adjustments with independent defaults, trapezoidal rule between dates.

    The first default stops the contract, so each leg carries the survival of the other party.
    DVA and FBA both reward the bank for its own spread: do not add them up.
    """

    t = exposure.times

    # Survival probabilities of both parties.
    s_cpty, s_bank = market.counterparty.survival(t), market.bank.survival(t)

    # Discounted exposure, averaged over each interval.
    positive = _average(exposure.discounts * exposure.positive)
    negative = _average(exposure.discounts * exposure.negative)
    alive = _average(s_cpty * s_bank) * np.diff(t) * market.funding_spread

    # Loss if the counterparty defaults first, gain if the bank does.
    loss = (1 - market.counterparty.recovery) * -np.diff(s_cpty) * _average(s_bank)
    gain = (1 - market.bank.recovery) * -np.diff(s_bank) * _average(s_cpty)
    per_path = positive @ loss
    half = len(per_path) // 2
    pairs = 0.5 * (per_path[:half] + per_path[half:])  # antithetic pairs are one sample

    return Xva(
        cva=float(per_path.mean()),
        dva=float((negative @ gain).mean()),
        fca=float((positive @ alive).mean()),
        fba=float((negative @ alive).mean()),
        cva_error=float(pairs.std(ddof=1) / np.sqrt(half)),
    )


# -----------------------------------------------------------------------------
# Wrong-way risk
# -----------------------------------------------------------------------------


def wrong_way_cva(exposure: Exposure, market: Market, dependence: float) -> float:
    """CVA when the counterparty hazard rate moves with rates (Hull and White, 2012).

    hazard = exp(a(t) + dependence * x / sd(x)), with a(t) chosen so that the average survival
    still matches the CDS curve. Positive dependence: default is more likely when rates rise.
    """

    t = exposure.times
    survival = market.counterparty.survival(t)
    bank = _average(market.bank.survival(t))
    alive = np.ones(len(exposure.values))
    discounted = _average(exposure.discounts * exposure.positive)
    total = 0.0

    for k, dt in enumerate(np.diff(t)):
        sd = float(np.sqrt(market.model.factor_variance(t[k + 1])))

        # Paths with high rates get a higher hazard rate.
        shape = np.exp(dependence * exposure.factors[:, k + 1] / sd)

        # Level that keeps the average survival on the CDS curve.
        level = brentq(
            lambda a, shape=shape, dt=dt, k=k, alive=alive: float(
                (alive * np.exp(-a * shape * dt)).mean() - survival[k + 1]
            ),
            0.0,
            100.0,
            xtol=1e-14,
        )

        still = alive * np.exp(-level * shape * dt)
        total += float((discounted[:, k] * (alive - still)).mean()) * bank[k]
        alive = still

    return (1.0 - market.counterparty.recovery) * total


# -----------------------------------------------------------------------------
# Sensitivities
# -----------------------------------------------------------------------------


def sensitivities(
    swaps: list[Swap],
    market: Market,
    cds_maturities,
    cds_spreads,
    csa: Csa | None = None,
    **kwargs,
) -> dict[str, float]:
    """CVA change for one basis point, by central differences with the same random numbers."""

    bp = 1e-4

    def cva(m: Market) -> float:
        return compute_xva(simulate_exposure(swaps, m, csa, **kwargs), m).cva

    def with_curve(shift: float) -> Market:
        curve = market.curve.shifted(shift)
        cds = DefaultCurve.from_cds(
            cds_maturities, cds_spreads, curve, market.counterparty.recovery
        )

        return replace(market, curve=curve, counterparty=cds)

    def with_spread(shift: float) -> Market:
        cds = DefaultCurve.from_cds(
            cds_maturities,
            np.asarray(cds_spreads) + shift,
            market.curve,
            market.counterparty.recovery,
        )

        return replace(market, counterparty=cds)

    def with_volatility(shift: float) -> Market:
        return replace(market, volatility=market.volatility + shift)

    bumps = {
        "Rates +1bp": with_curve,
        "CDS +1bp": with_spread,
        "Volatility +1bp": with_volatility,
    }

    return {name: (cva(f(bp)) - cva(f(-bp))) / 2 for name, f in bumps.items()}
