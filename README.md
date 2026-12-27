# XVA engine

CVA, DVA and FVA for a portfolio of interest rate swaps, simulated under a Hull-White model fitted
to the US Treasury curve, with netting, collateral and wrong-way risk.

![Exposure](results/exposure.png)

Four swaps, 270 million of notional, 50,000 paths. In thousands of dollars:

| Set-up | CVA | DVA | Peak PFE 97.5% (millions) |
|---|---|---|---|
| No netting | 525 | 201 | 17.9 |
| Netting | 280 | 97 | 13.0 |
| Netting and margin, 2 million threshold | 123 | 40 | 3.2 |
| Netting and margin, no threshold | 26 | 12 | 1.8 |

- Exposure of a single swap matches the Jamshidian swaption price; bond options match QuantLib.
- Wrong-way risk moves CVA from 280 to 427 when the counterparty gets riskier as rates rise.
- Limits: credit spreads and Hull-White parameters are illustrative, not market quotes.

```bash
pip install -e ".[dev]"
pytest
xvaengine --out results
```

Data: US Treasury par yields through a
[public GitHub mirror](https://github.com/epogrebnyak/data-ust), downloaded on first run.
