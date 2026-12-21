"""One-factor Hull-White model, fitted exactly to the initial curve.

The short rate is r(t) = x(t) + alpha(t) with dx = -a x dt + sigma dW and x(0) = 0.
alpha never has to be computed: it only enters through the initial discount factors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from .curves import DiscountCurve


@dataclass(frozen=True)
class HullWhite:
    curve: DiscountCurve
    mean_reversion: float
    volatility: float

    def b(self, tau):
        return -np.expm1(-self.mean_reversion * np.asarray(tau)) / self.mean_reversion

    def integral_variance(self, tau):
        """Variance of the integral of x over a period of length tau."""

        a, tau = self.mean_reversion, np.asarray(tau)
        inner = tau + (2.0 * np.exp(-a * tau) - 0.5 * np.exp(-2.0 * a * tau) - 1.5) / a

        return (self.volatility / a) ** 2 * inner

    def factor_variance(self, t):
        a = self.mean_reversion
        return self.volatility**2 * -np.expm1(-2.0 * a * np.asarray(t)) / (2.0 * a)

    def bond(self, t: float, maturity, x: np.ndarray) -> np.ndarray:
        """P(t, T) for each path (rows) and each maturity (columns)."""

        maturity = np.atleast_1d(np.asarray(maturity, dtype=float))
        v = self.integral_variance
        convexity = 0.5 * (v(maturity - t) - v(maturity) + v(t))
        forward = self.curve.discount(maturity) / self.curve.discount(t)

        return forward * np.exp(convexity - np.multiply.outer(x, self.b(maturity - t)))

    def simulate(
        self, times: np.ndarray, paths: int, seed: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact joint simulation of the factor and the discount factor, with antithetic paths.

        Returns two arrays of shape (paths, len(times)).
        """

        if paths % 2:
            raise ValueError(
                "use an even number of paths: they come in antithetic pairs"
            )

        rng = np.random.default_rng(seed)
        x = np.zeros(paths)
        integral = np.zeros(paths)

        factors, discounts = (
            np.empty((paths, len(times))),
            np.empty((paths, len(times))),
        )

        previous = 0.0

        for k, t in enumerate(times):
            dt = t - previous

            if dt > 0:
                # Two shocks per step: one for the factor, one for its integral.
                z = rng.standard_normal((2, paths // 2))
                z = np.concatenate([z, -z], axis=1)

                # Joint normal law of the factor and its integral over the step.
                var_x, var_i = self.factor_variance(dt), self.integral_variance(dt)
                cov = 0.5 * self.volatility**2 * self.b(dt) ** 2
                loading = cov / np.sqrt(var_x)
                rest = np.sqrt(max(var_i - loading**2, 0.0))
                integral = integral + self.b(dt) * x + loading * z[0] + rest * z[1]
                x = np.exp(-self.mean_reversion * dt) * x + np.sqrt(var_x) * z[0]

            factors[:, k] = x
            discounts[:, k] = self.curve.discount(t) * np.exp(
                -0.5 * self.integral_variance(t) - integral
            )
            previous = t

        return factors, discounts

    def bond_put(self, expiry: float, maturity, strike) -> np.ndarray:
        discount = self.curve.discount
        sd = np.sqrt(self.factor_variance(expiry)) * self.b(
            np.asarray(maturity) - expiry
        )
        forward = discount(maturity) / (discount(expiry) * strike)
        h = np.log(forward) / sd + 0.5 * sd

        return strike * discount(expiry) * norm.cdf(sd - h) - discount(
            maturity
        ) * norm.cdf(-h)

    def swaption(self, expiry: float, dates, coupons, payer: bool = True) -> float:
        """Option to enter a swap at `expiry` (Jamshidian, 1989).

        `coupons` are the fixed payments (rate times year fraction) on `dates`; the floating
        leg is worth 1 - P(expiry, last date) at expiry.
        """

        dates = np.asarray(dates, dtype=float)
        amounts = np.asarray(coupons, dtype=float).copy()
        amounts[-1] += 1.0

        def excess(x: float) -> float:
            return float(self.bond(expiry, dates, np.array([x]))[0] @ amounts - 1.0)

        # Jamshidian: at this value of the factor, the swap is worth zero at expiry.
        critical = brentq(excess, -2.0, 2.0, xtol=1e-14)

        # The option on the coupon bond becomes a sum of options on zero-coupon bonds.
        strikes = self.bond(expiry, dates, np.array([critical]))[0]
        put = float(amounts @ self.bond_put(expiry, dates, strikes))

        if payer:
            return put

        discount = self.curve.discount
        swap = float(discount(expiry) - amounts @ discount(dates))

        return put - swap
