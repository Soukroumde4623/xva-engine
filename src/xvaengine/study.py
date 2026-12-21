"""Worked example: `xvaengine --out results`."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .curves import DefaultCurve, DiscountCurve
from .swaps import Swap, par_rate
from .xva import (
    Csa,
    Market,
    compute_xva,
    sensitivities,
    simulate_exposure,
    wrong_way_cva,
)

DATE = "2022-03-11"
# Illustrative credit data, not quotes: roughly a BBB corporate facing an A-rated bank.
CDS_MATURITIES = [1.0, 3.0, 5.0, 7.0, 10.0]
COUNTERPARTY_SPREADS = [0.0060, 0.0100, 0.0140, 0.0160, 0.0180]
BANK_SPREADS = [0.0025, 0.0040, 0.0060, 0.0070, 0.0080]
FUNDING_SPREAD = 0.0060


def build_market() -> Market:
    curve = DiscountCurve.from_treasury(DATE)

    return Market(
        curve=curve,
        counterparty=DefaultCurve.from_cds(CDS_MATURITIES, COUNTERPARTY_SPREADS, curve),
        bank=DefaultCurve.from_cds(CDS_MATURITIES, BANK_SPREADS, curve),
        funding_spread=FUNDING_SPREAD,
    )


def build_portfolio(curve: DiscountCurve) -> list[Swap]:
    """Four swaps in millions, one of them off-market, with partly offsetting directions."""
    return [
        Swap(100.0, par_rate(curve, 10), 10, pay_fixed=True),
        Swap(80.0, par_rate(curve, 5), 5, pay_fixed=False),
        Swap(50.0, par_rate(curve, 7) + 0.005, 7, pay_fixed=False),
        Swap(40.0, par_rate(curve, 3), 3, pay_fixed=True),
    ]


def plot(open_exposure, margined, path: Path) -> None:
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)

    panels = (
        (axes[0], open_exposure, "Without collateral"),
        (axes[1], margined, "With daily margin, 10-day margin period"),
    )

    for ax, e, title in panels:
        ax.plot(
            e.times, e.potential_future(), color="#d97706", lw=1.6, label="PFE 97.5%"
        )

        ax.plot(
            e.times,
            e.expected_positive(),
            color="#2563eb",
            lw=1.6,
            label="Expected positive",
        )

        ax.plot(
            e.times,
            -e.expected_negative(),
            color="#1f2937",
            lw=1.6,
            label="Expected negative",
        )

        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("Years")
        ax.grid(axis="y", color="#e5e7eb", lw=0.7)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Exposure (millions)")
    axes[0].legend(frameon=False)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--out", default="results")
    parser.add_argument("--paths", type=int, default=50_000)

    args = parser.parse_args()
    out = Path(args.out)

    out.mkdir(parents=True, exist_ok=True)

    market = build_market()
    swaps = build_portfolio(market.curve)
    run = {"paths": args.paths}

    profiles = {
        "No netting": simulate_exposure(swaps, market, netting=False, **run),
        "Netting": simulate_exposure(swaps, market, **run),
        "Netting, CSA threshold 2m": simulate_exposure(
            swaps, market, Csa(threshold=2.0), **run
        ),
        "Netting, CSA threshold 0": simulate_exposure(swaps, market, Csa(), **run),
    }

    rows = {}

    for name, e in profiles.items():
        x = compute_xva(e, market)

        rows[name] = {
            "CVA": x.cva,
            "MC error": x.cva_error,
            "DVA": x.dva,
            "FCA": x.fca,
            "FBA": x.fba,
            "Peak PFE": e.potential_future().max() / 1000,
        }

    table = pd.DataFrame(rows).T * 1000  # thousands

    table.to_csv(out / "xva.csv", float_format="%.3f")

    print(
        "Thousands of dollars\n"
        + table.round(1).to_string()
        + "\n(peak PFE in millions)\n"
    )

    open_exposure = profiles["Netting"]
    single = simulate_exposure(swaps[:1], market, **run)

    wrong = pd.DataFrame(
        {
            b: {
                "Portfolio": wrong_way_cva(open_exposure, market, b) * 1000,
                "10-year payer swap": wrong_way_cva(single, market, b) * 1000,
            }
            for b in (-0.5, 0.0, 0.5)
        }
    )

    wrong.columns.name = "dependence"

    wrong.to_csv(out / "wrong_way.csv", float_format="%.3f")

    print(
        "CVA with dependence between rates and default\n"
        + wrong.round(1).to_string()
        + "\n"
    )

    greeks = pd.Series(
        sensitivities(swaps, market, CDS_MATURITIES, COUNTERPARTY_SPREADS, **run)
    )

    (greeks * 1000).to_csv(
        out / "sensitivities.csv", float_format="%.4f", header=["CVA change"]
    )
    print("CVA sensitivities\n" + (greeks * 1000).round(2).to_string())
    plot(open_exposure, profiles["Netting, CSA threshold 0"], out / "exposure.png")


if __name__ == "__main__":
    main()
