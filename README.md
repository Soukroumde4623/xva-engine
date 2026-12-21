# XVA engine

Counterparty exposure and valuation adjustments (CVA, DVA, FVA) for a portfolio of interest rate
swaps, with netting, collateral and wrong-way risk.

![Exposure](results/exposure.png)

## What it does

| Step | Method |
|---|---|
| Discount curve | Bootstrap from US Treasury par yields |
| Credit curves | Hazard rates bootstrapped from CDS spreads |
| Rates | One-factor Hull-White, exact joint simulation of the rate and the discount factor |
| Exposure | Monthly profile over the life of the trades, fixed floating coupons included |
| Mitigation | Netting, two-way margin with threshold and 10-day margin period of risk |
| Adjustments | Bilateral CVA and DVA with first-to-default, funding cost and benefit |
| Wrong-way risk | Hazard rate linked to rates (Hull and White, 2012) |
| Sensitivities | Rates, CDS spread and volatility, by common random numbers |

## Example

Four swaps with 270 million of notional, partly offsetting, one of them off-market. Treasury curve
of 11 March 2022, 50,000 paths. In thousands of dollars:

| Set-up | CVA | DVA | Funding cost | Funding benefit | Peak PFE 97.5% (millions) |
|---|---|---|---|---|---|
| No netting | 525 | 201 | 196 | 166 | 17.9 |
| Netting | 280 | 97 | 94 | 64 | 13.0 |
| Netting and margin, 2 million threshold | 123 | 40 | 45 | 28 | 3.2 |
| Netting and margin, no threshold | 26 | 12 | 9 | 9 | 1.8 |

- **Collateral does not remove CVA.** Values still move during the 10-day margin period, and coupons
  paid after the last margin call create the spikes on the right-hand chart.
- **Wrong-way risk matters.** Here the bank pays fixed on the largest swap, so it gains when rates
  rise. If the counterparty also becomes riskier when rates rise, CVA goes from 280 to 427. With the
  opposite link it falls to 162.
- **DVA and funding benefit overlap.** Both reward the bank for its own spread, so they must not be
  added together.

CVA moves by 1.9 for one basis point on rates, 1.4 on the CDS spread and 2.6 on the Hull-White
volatility.

## Checks

- The discounted positive exposure of a single swap must equal the price of a European swaption. The
  simulation matches the closed form of Jamshidian (1989) within Monte Carlo error.
- Discounted bonds, and swap values plus the coupons already paid, are martingales.
- Bond options and swaptions agree with [QuantLib](https://www.quantlib.org) to 12 decimals.
- The DVA of one side equals the CVA of the other.
- With no dependence, the wrong-way model gives back the standard CVA.

## Assumptions

- **Credit spreads and Hull-White parameters are illustrative.** They are not market quotes. Mean
  reversion is 3% and volatility 0.9%. A desk would calibrate them to swaptions.
- The Treasury curve is used for both discounting and projection. In practice, SOFR swaps would be used.
- There is no initial margin, no minimum transfer amount and no day count or calendar adjustment.
- The bank is assumed to pay its coupons during the margin period, which is the conservative choice.

## Run it

```bash
pip install -e ".[dev]"
pytest
xvaengine --out results
```

Monte Carlo standard errors on CVA are below 0.5%.

## Data

Par yields published by the US Treasury, downloaded on first run through a
[public GitHub mirror](https://github.com/epogrebnyak/data-ust).

## References

- Hull, White (1990), *Pricing Interest-Rate-Derivative Securities*
- Jamshidian (1989), *An Exact Bond Option Formula*
- Hull, White (2012), *CVA and Wrong-Way Risk*
- Gregory (2020), *The xVA Challenge*
