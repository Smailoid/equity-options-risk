# Equity & Options Portfolio Risk: Pricing, VaR and Backtesting

An educational Python project connecting **equity option pricing** to **market risk measurement and model validation**. A portfolio of three equities and two European options is analysed using historical simulation, parametric approximations and Monte Carlo, followed by Expected Shortfall, a historical stress-window search and VaR backtesting.

**Author:** Ismail OUAZZANI CHAHDI  
**Starting material:** notebook templates and exercise framework shared by **[Flavien AMA NGANKAM](https://www.linkedin.com/in/flavien-ama)**, Head of Quantitative Engineering, Structured Solutions at Amundi. See [Acknowledgements](#acknowledgements).

The six notebooks are written in French. This README provides an English overview of the methods, reference results and execution workflow.

## Project report

The [eight-page project summary (PDF, in French)](docs/synthese_var.pdf) presents the portfolio, pricing checks, VaR methods, covariance estimators, Expected Shortfall, historical stress window, backtesting results and limitations.

## Main findings

- At the reference date, full-revaluation Gaussian Monte Carlo produces a one-day 99% VaR of **EUR 55,860**, compared with **EUR 66,175** for full-history historical simulation.
- At the same covariance, Student(5) scenarios increase the Monte Carlo VaR to **EUR 62,318**. Matching covariance does not imply matching tail risk.
- The delta-gamma correction reduces the Gaussian parametric VaR by about **1%** for this portfolio of long options. At equal EWMA covariance, it does not improve the reported backtest diagnostics.
- The expanding Gaussian model has the closest overall exception frequency to 1%, but its exceptions fail the independence test. **None of the seven backtested methods passes both diagnostics at the 5% significance level.**

These findings apply to the portfolio, sample and assumptions below. They are not trading performance results.

## Portfolio and reference data

Reference valuation date: **16 October 2026**. The supplied price cache contains **5,064 price observations** from **2 January 2007 to 16 October 2026**, producing **5,063 aligned daily log-return vectors**.

| Position | Quantity | Reference parameters |
| --- | ---: | --- |
| LVMH equity | 1,260 | Spot: EUR 397.00 |
| TotalEnergies equity | 6,200 | Spot: EUR 80.71 |
| Airbus equity | 2,510 | Spot: EUR 198.82 |
| Long European call on LVMH | 760 | Strike: EUR 397.00; maturity: 1 year; volatility: approximately 27.2% |
| Long European put on Airbus | 1,260 | Strike: EUR 178.938; maturity: 1 year; volatility: approximately 29.1% |

One option unit represents one underlying unit in this exercise; no additional contract multiplier is applied. Displayed prices and volatilities are rounded.

### Shared conventions

- Black-Scholes pricing without explicit dividends, with a constant continuously compounded risk-free rate of **2%**.
- Option volatilities are historical proxies: the standard deviation of the last **252 daily log returns**, annualised using 252 trading days. They are held constant across scenarios.
- Positions, reference spots, strikes and option parameters are fixed when replaying past return shocks.
- Scenario P&L uses `dt=0`: remaining option maturities do not decrease. Theta is implemented and checked, but time decay is not included in these scenario P&Ls.
- Covariance estimators assume zero mean and use uncentred return cross-products.

Historical P&Ls represent **past shocks applied to the reference portfolio**, rather than the realised performance of a portfolio held throughout the sample.

## Notebooks

Run the notebooks in the following order, from the project root.

| Notebook | Scope |
| --- | --- |
| [01_valorisation_et_grecques.ipynb](01_valorisation_et_grecques.ipynb) | Black-Scholes prices and Greeks; put-call parity; finite-difference checks; delta and delta-gamma approximations. |
| [02_pnl_et_var_historique.ipynb](02_pnl_et_var_historique.ipynb) | Scenario P&L engine; historical VaR; estimation windows and interpolation; bootstrap uncertainty; overlapping ten-day returns; rolling VaR. |
| [03_var_parametrique.ipynb](03_var_parametrique.ipynb) | Delta-normal VaR; delta-gamma cumulants and Cornish-Fisher; constant, expanding, moving-window and EWMA covariance; optional GARCH comparison. |
| [04_var_monte_carlo.ipynb](04_var_monte_carlo.ipynb) | Correlated Gaussian and covariance-normalised Student scenarios; full revaluation; quantile convergence; antithetic sampling. |
| [05_svar_et_es.ipynb](05_svar_et_es.ipynb) | Historical and Gaussian Expected Shortfall; fractional tail observations; search for a historical stress window. |
| [06_backtesting_et_synthese.ipynb](06_backtesting_et_synthese.ipynb) | One-day-ahead VaR alignment; exception counts; Kupiec and Christoffersen tests; crisis diagnostics; comparison table. |

## Methods

### Scenario generation and portfolio revaluation

For a log-return scenario $R$, prices are reconstructed as $S^{scen}=S_0\exp(R)$. The scenario P&L is the difference between the revalued portfolio and its initial value, using the same position universe on both sides.

At confidence level $c$, VaR is reported using the P&L convention:

```math
\mathrm{VaR}_c = -q_{1-c}(\mathrm{PnL})
```

Historical simulation preserves the cross-sectional return vectors observed on the same dates. Monte Carlo generates Gaussian or multivariate Student scenarios using Cholesky correlation. For Student scenarios with $\nu>2$, a common chi-square scale per scenario preserves the requested covariance.

### Parametric approximations

With euro-delta vector $D$ and daily return covariance $\Sigma$, the Gaussian linear model gives:

```math
\mathrm{VaR}^{\mathrm{DN}}_c = \Phi^{-1}(c)\sqrt{D^\top\Sigma D}
```

The notebook's delta-gamma approximation is

```math
Q = D^\top R + \frac{1}{2}\sum_i G_iR_i^2
```

where $G_i=S_i^2\partial^2V/\partial S_i^2$. Analytic cumulants of this Gaussian quadratic form provide the skewness and excess kurtosis used in the Cornish-Fisher quantile approximation. Its quantile is checked against simulation of the same $Q$.

This approximation treats log returns as small simple returns. A consistent second-order expansion directly in log returns would replace each $G_i$ by $G_i+D_i$. The full-revaluation comparisons therefore include the log-to-price conversion as well as option convexity.

## Reference results

### One-day 99% VaR

For the parametric and Monte Carlo rows below, covariance is estimated over the full cached history. Monte Carlo results use **500,000 scenarios** and **seed 0**.

| Method | VaR, EUR |
| --- | ---: |
| Delta-normal | 57,616.70 |
| Delta-gamma, Cornish-Fisher | 57,031.03 |
| Gaussian Monte Carlo, full revaluation | 55,859.65 |
| Student(5) Monte Carlo, full revaluation | 62,318.21 |
| Historical simulation, full history | 66,174.92 |

The difference between delta-normal and Gaussian Monte Carlo combines the change in P&L function and the log-to-price conversion. On equities alone, linear Monte Carlo agrees with the closed form to approximately **0.032%**, while exact revaluation gives a VaR about **2% lower** than the linear calculation.

Historical estimation is also sensitive to the window: the latest 250-day historical VaR is **EUR 40,625.90**, compared with **EUR 55,656.96** for 500 days.

### Expected Shortfall and historical stress

| Method | ES 99%, EUR | ES 97.5%, EUR |
| --- | ---: | ---: |
| Historical, latest 250 days | 50,496.48 | 40,832.96 |
| Historical, full history | 93,164.47 | 70,767.00 |
| Delta-normal, full-history covariance | 66,009.41 | 57,900.40 |
| Gaussian Monte Carlo, full revaluation | 63,718.48 | 56,101.70 |
| Student(5) Monte Carlo, full revaluation | 82,025.74 | 65,141.90 |

The project's **SVaR** is defined as the maximum rolling 250-day historical VaR of the reference portfolio. It is **EUR 138,886.78**, approximately **3.42 times** the current 250-day VaR. The first maximum occurs for the window **21 June 2019 to 11 June 2020**.

With 500-day windows, the maximum changes to **EUR 107,778**, with a window ending on **14 January 2009**. The selected stress episode depends on the estimation window and portfolio exposures. This is an educational stress-window construction, not a complete regulatory capital implementation.

### VaR backtesting

Each P&L is compared with the VaR computed at the previous date. After a common warm-up and a one-day shift, the backtest contains **4,563 dates**, from **16 December 2008 to 16 October 2026**. A 99% VaR implies **45.63 expected exceptions on average**, under correct calibration.

| Method | Exceptions | Rate | Kupiec p-value | Independence p-value |
| --- | ---: | ---: | ---: | ---: |
| Historical 250 days | 70 | 1.534% | 0.000774 | 0.000689 |
| Historical 500 days | 60 | 1.315% | 0.041407 | 0.000010 |
| Gaussian expanding covariance | 44 | 0.964% | 0.807254 | 0.008642 |
| Gaussian moving window, 60 days | 78 | 1.709% | 0.000012 | 0.012475 |
| Gaussian moving window, 250 days | 72 | 1.578% | 0.000296 | 0.006097 |
| Gaussian EWMA, lambda = 0.94 | 78 | 1.709% | 0.000012 | 0.012475 |
| Delta-gamma EWMA, lambda = 0.94 | 78 | 1.709% | 0.000012 | 0.012475 |

Kupiec tests unconditional exception coverage. The final column reports the **first-order independence test** (`p_ind`) from Christoffersen, not the combined conditional coverage p-value (`p_cc`).

At a 5% significance level, only the expanding Gaussian method is not rejected by Kupiec; all seven methods are rejected by the independence test. A non-rejection does not establish that a model is correct, and correct overall coverage can conceal crisis-period exception clustering.

The full-revaluation Monte Carlo methods are evaluated at the reference date but are **not backtested daily** in this project.

## Numerical checks

Checks are included directly in the notebooks:

- Black-Scholes reference prices, put-call parity and finite-difference Greeks.
- Zero-shock P&L at `dt=0` and an exact equities-only P&L identity.
- Vectorised covariance estimators compared with reference calculations.
- Gaussian linear Monte Carlo VaR compared with the analytic formula.
- Simulated covariance and tail diagnostics for Gaussian and Student scenarios.
- Analytic quadratic-form cumulants compared with Monte Carlo moments.
- Expected Shortfall checked on hand-calculated integer and fractional tails.
- Kupiec and independence tests assessed on simulated independent and clustered exceptions.

Simulation seeds are fixed for the reference experiments. Quantile precision is studied through repeated runs; increasing the number of scenarios reduces sampling error, not model misspecification.

## Installation and execution

Use **Python 3.12** and a dedicated environment. From the directory containing the notebooks, modules and `prix_cache.csv`:

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

Select the kernel associated with that environment. Run notebooks **01 through 06** in order; restart the kernel before a complete run of each notebook and save the outputs afterwards.

Dependencies include NumPy, pandas, SciPy, Matplotlib, Jupyter, yfinance and arch. The `arch` package is used for the GARCH bonus in notebook 3.

**Notebook/module synchronisation:** several notebooks contain a `%%writefile` cell that rewrites a Python module. Keep that cell consistent with the corresponding `.py` file. When editing modules directly, save the file and reload it in the notebook.

### Data cache

`donnees.charger_prix()` reads `prix_cache.csv` from the current working directory when present. If it is absent, it attempts to download adjusted closing prices through yfinance for `MC.PA`, `TTE.PA` and `AIR.PA`, starting in 2007.

The reference results above rely on the supplied cache. Re-downloading prices can change the sample end date, adjusted historical values, portfolio parameters and results. Keep the reference cache to reproduce this exercise.

The loader also provides an explicitly labelled synthetic fallback via `VAR_SYNTH=1` when downloading fails. Synthetic data are intended for code testing only and must not be used to claim the empirical results reported here.

## Python modules

| File | Responsibility |
| --- | --- |
| `donnees.py` | Price loading, cache and reference portfolio definition. |
| `bs.py` | European option prices and Greeks. |
| `portefeuille.py` | Portfolio revaluation and euro sensitivities. |
| `var_hist.py` | Scenario P&L, historical VaR and rolling VaR. |
| `var_param.py` | Covariance estimation, delta-normal, cumulants and Cornish-Fisher. |
| `var_mc.py` | Correlated scenario generation and full-revaluation Monte Carlo VaR. |
| `es.py` | Expected Shortfall and historical stress-window search. |
| `backtest.py` | Exceptions, traffic-light counts and statistical backtests. |

## Limitations and possible extensions

- **Fixed option volatilities and no dynamic smile/skew:** scenario P&Ls omit volatility-surface moves and vega risk.
- **Constant rates and no explicit dividends:** pricing and scenario factors are simplified; adjusted historical prices also require a clear data convention.
- **Frozen maturities and positions:** no scenario time decay or historical trading strategy is reconstructed.
- **Gaussian/Student scenarios are i.i.d.:** a static Student law does not reproduce volatility clustering. Using an EWMA covariance alone does not simulate future conditional volatility paths.
- **Tail estimation is noisy:** at 99% confidence, a 250-day window contains only 2.5 tail observations in probability mass; interpolation and extreme losses matter.
- **The square-root-of-time rule is approximate here:** direct ten-day historical full-revaluation VaR is approximately EUR 189,444, versus EUR 209,263 obtained by scaling one-day VaR by the square root of ten.
- **Backtest scope:** covariance estimates use information available at each date, but shocks are evaluated on a portfolio and option parameters fixed at the reference date. This is not a fully point-in-time reconstruction of a historical strategy.

Possible next steps include a log-coordinate-consistent second-order approximation, conditional Student/GARCH or filtered historical simulation, explicit time decay, volatility and rate scenarios, and uncertainty estimates adapted to dependent observations. These are extensions, not completed features.

## Acknowledgements

Thank you to **[Flavien AMA NGANKAM](https://www.linkedin.com/in/flavien-ama)**, Head of Quantitative Engineering, Structured Solutions at Amundi, for sharing the original notebook templates, exercise framework and provided utilities, and for allowing their publication with attribution.

This repository documents my completed implementations, numerical checks and interpretation of the exercise. The original templates and supplied components are credited to Flavien AMA NGANKAM.
