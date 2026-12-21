from dataclasses import replace

import numpy as np
import pytest

from xvaengine.curves import DefaultCurve, DiscountCurve
from xvaengine.hullwhite import HullWhite
from xvaengine.swaps import Swap, par_rate, swap_values
from xvaengine.xva import (
    Csa,
    Exposure,
    Market,
    compute_xva,
    sensitivities,
    simulate_exposure,
    wrong_way_cva,
)

CURVE = DiscountCurve(
    np.array([0.5, 2.0, 5.0, 10.0]), np.array([0.01, 0.018, 0.024, 0.028])
)
CDS = ([1.0, 3.0, 5.0, 10.0], [0.006, 0.010, 0.014, 0.018])
RISKY = DefaultCurve.from_cds(*CDS, CURVE)
SAFE = DefaultCurve(np.array([1.0]), np.array([0.0]))


@pytest.fixture(scope="module")
def market():
    return Market(CURVE, RISKY, SAFE, funding_spread=0.005, volatility=0.01)


# Curves


def test_bootstrap_reprices_par_bonds():
    par = [0.01, 0.015, 0.02, 0.025]
    curve = DiscountCurve.from_par_yields([0.5, 1.0, 5.0, 10.0], par)

    for maturity, y in zip([1.0, 5.0, 10.0], par[1:], strict=True):
        dates = np.arange(1, round(2 * maturity) + 1) / 2
        price = y / 2 * curve.discount(dates).sum() + curve.discount(maturity)
        assert price == pytest.approx(1.0)


def test_cds_bootstrap_reprices_quotes_and_follows_the_credit_triangle():
    for maturity, spread in zip(*CDS, strict=True):
        assert RISKY.cds_value(maturity, spread, CURVE) == pytest.approx(0.0, abs=1e-12)

    flat = DefaultCurve.from_cds([5.0], [0.012], CURVE)
    assert flat.hazards[0] == pytest.approx(0.012 / 0.6, rel=0.01)


def test_survival_is_continuous_and_decreasing():
    s = RISKY.survival(np.linspace(0, 15, 400))
    assert s[0] == 1.0 and np.all(np.diff(s) < 0) and np.abs(np.diff(s)).max() < 0.005


# Hull-White


def test_simulation_is_consistent_with_the_initial_curve():
    model = HullWhite(CURVE, 0.05, 0.012)
    times = np.array([0.7, 3.0, 8.0])
    x, d = model.simulate(times, 200_000, seed=1)

    for k, t in enumerate(times):
        error = d[:, k].std() / np.sqrt(len(d))
        assert abs(d[:, k].mean() - CURVE.discount(t)) < 4 * error
        tradable = d[:, k] * model.bond(t, 10.0, x[:, k])[:, 0]
        assert abs(
            tradable.mean() - CURVE.discount(10.0)
        ) < 4 * tradable.std() / np.sqrt(len(d))
        assert x[:, k].var() == pytest.approx(model.factor_variance(t), rel=0.02)


def test_swaption_parity_and_monte_carlo():
    model = HullWhite(CURVE, 0.05, 0.012)
    dates, coupons = np.arange(3, 11) / 2, np.full(8, 0.0125)
    payer = model.swaption(1.0, dates, coupons)
    receiver = model.swaption(1.0, dates, coupons, payer=False)
    forward = (
        CURVE.discount(1.0) - CURVE.discount(5.0) - coupons @ CURVE.discount(dates)
    )
    assert payer - receiver == pytest.approx(forward)
    x, d = model.simulate(np.array([1.0]), 400_000, seed=2)
    bonds = model.bond(1.0, dates, x[:, 0])
    payoff = d[:, 0] * np.maximum(1 - bonds[:, -1] - bonds @ coupons, 0)
    assert abs(payoff.mean() - payer) < 4 * payoff.std() / np.sqrt(len(d))


# Swaps


def test_par_swap_is_worth_zero_today_and_at_maturity(market):
    swap = Swap(100.0, par_rate(CURVE, 5), 5)
    times = np.arange(0, 61) / 12
    x, _ = market.model.simulate(times, 10, seed=3)
    values = swap_values(swap, market.model, times, x)

    np.testing.assert_allclose(values[:, 0], 0.0, atol=1e-10)
    np.testing.assert_allclose(values[:, -1], 0.0)

    opposite = swap_values(replace(swap, pay_fixed=False), market.model, times, x)

    np.testing.assert_allclose(opposite, -values)


def test_value_plus_reinvested_cash_flows_is_a_martingale(market):
    """Checks the values between coupon dates, including the floating coupon already fixed."""

    swap = Swap(1.0, 0.03, 2)
    times = np.arange(0, 25) / 12
    model = market.model
    x, d = model.simulate(times, 200_000, seed=4)
    v = swap_values(swap, model, times, x)
    gain = d * v

    for k, t in enumerate(times):
        if t > 0 and np.isclose(t * 4 % 1, 0):
            coupon = 1 / model.bond(times[k - 3], t, x[:, k - 3])[:, 0] - 1
            gain[:, k:] += (d[:, k] * coupon)[:, None]

        if t > 0 and np.isclose(t * 2 % 1, 0):
            gain[:, k:] -= (d[:, k] * 0.015)[:, None]

    error = gain.std(axis=0) / np.sqrt(len(gain))
    assert np.all(np.abs(gain.mean(axis=0) - v[0, 0]) <= 4 * error + 1e-12)


# Exposure and XVA


@pytest.mark.parametrize("pay_fixed", [True, False])
def test_discounted_exposure_equals_swaption_prices(market, pay_fixed):
    swap = Swap(1.0, 0.027, 5, pay_fixed)
    e = simulate_exposure([swap], market, paths=100_000)
    discounted = e.discounts * e.positive

    for t in (1.0, 2.5, 4.0):
        k = int(np.searchsorted(e.times, t - 1e-6))
        dates = swap.fixed_dates[swap.fixed_dates > t + 1e-9]
        price = market.model.swaption(t, dates, np.full(len(dates), 0.0135), pay_fixed)
        error = discounted[:, k].std() / np.sqrt(len(discounted))
        assert abs(discounted[:, k].mean() - price) < 4 * error


def test_cva_of_a_constant_exposure_has_a_closed_form(market):
    t = np.arange(0, 121) / 12
    ones = np.ones((4, len(t)))
    e = Exposure(t, 0 * ones, ones, 10 * ones)
    expected = 0.6 * 10 * (1 - RISKY.survival(10.0))
    assert compute_xva(e, market).cva == pytest.approx(expected)


def test_netting_and_collateral_reduce_cva(market):
    swaps = [Swap(100, 0.027, 10), Swap(80, 0.024, 7, pay_fixed=False)]
    gross = compute_xva(simulate_exposure(swaps, market, netting=False), market).cva
    net = compute_xva(simulate_exposure(swaps, market), market).cva
    soft = compute_xva(simulate_exposure(swaps, market, Csa(threshold=3.0)), market).cva
    hard = compute_xva(simulate_exposure(swaps, market, Csa()), market).cva
    assert gross > net > soft > hard > 0


def test_instant_margin_removes_the_exposure(market):
    e = simulate_exposure(
        [Swap(100, 0.027, 5)], market, Csa(margin_period=0.0), paths=1000
    )
    np.testing.assert_allclose(e.values, 0.0, atol=1e-9)


def test_dva_mirrors_the_cva_of_the_other_side(market):
    risky_bank = replace(market, counterparty=SAFE, bank=RISKY)
    swap = Swap(100, 0.027, 5)
    dva = compute_xva(simulate_exposure([swap], risky_bank), risky_bank).dva
    mirror = simulate_exposure([replace(swap, pay_fixed=False)], market)
    assert dva == pytest.approx(compute_xva(mirror, market).cva)


def test_wrong_way_risk(market):
    e = simulate_exposure([Swap(100, 0.027, 10)], market)
    neutral = wrong_way_cva(e, market, 0.0)
    assert neutral == pytest.approx(compute_xva(e, market).cva, rel=1e-9)
    assert wrong_way_cva(e, market, -0.5) < neutral < wrong_way_cva(e, market, 0.5)


def test_sensitivities_have_the_expected_signs(market):
    greeks = sensitivities([Swap(100, 0.027, 5)], market, *CDS, paths=4000)
    assert all(
        value > 0 for value in greeks.values()
    )  # payer swap: long rates, spread and vol


def test_invalid_requests_are_refused(market):
    with pytest.raises(ValueError):
        simulate_exposure([Swap(1, 0.02, 2)], market, Csa(), netting=False)

    with pytest.raises(ValueError):
        simulate_exposure([Swap(1, 0.02, 2)], market, paths=1001)
