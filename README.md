# bayesian-blacklitterman-lab

[![CI](https://github.com/taku629/bayesian-blacklitterman-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/taku629/bayesian-blacklitterman-lab/actions/workflows/ci.yml)

Bayesian quantitative finance research lab evaluating **Black-Litterman**, **Jorion (1986) Bayes-Stein Shrinkage**, **Posterior Predictive CVaR-95 LP Optimization (Rockafellar-Uryasev)**, and **Metropolis-Hastings MCMC Stochastic Volatility** on **real 10-year multi-asset ETF data** (`SPY, EFA, EEM, TLT, IEF, GLD, DBC, UUP`, 2,511 trading days).

## Key Components

1. **Black-Litterman Posterior (`src/bayeslab/black_litterman.py`)**: Equilibrium prior \(\Pi = \delta \Sigma w_{\text{mkt}}\) combined with causal relative momentum views \((P, Q, \Omega)\) to yield posterior mean \(\mu_{\text{BL}}\) and predictive covariance \(\Sigma_{\text{BL}} = \Sigma + [(\tau\Sigma)^{-1} + P^\top\Omega^{-1}P]^{-1}\).
2. **Bayes-Stein Empirical-Bayes Shrinkage**: Exact Jorion shrinkage intensity \(\phi\) pulling sample means toward the minimum-variance grand mean with posterior predictive covariance \(\Sigma_{\text{BS}}\).
3. **Posterior Predictive CVaR-95 LP**: Draws return scenarios from \((\mu_{\text{BL}}, \Sigma_{\text{BL}})\) and solves the exact Rockafellar-Uryasev linear program via HiGHS.
4. **Metropolis-Hastings MCMC Stochastic Volatility (`src/bayeslab/mcmc_sv.py`)**: Estimates latent log-volatility AR(1) parameters \((\mu, \phi, \sigma_\eta)\) on real SPY returns with credible intervals, acceptance diagnostics, and Effective Sample Size (ESS).

## Verified OOS Results (Real 10Y 8-ETF Panel, Monthly Rebalance, 5 bps TC)

| Strategy | CAGR | Ann. Vol | Sharpe | MaxDD | Daily CVaR-95 | Avg Monthly Turnover |
|---|---:|---:|---:|---:|---:|---:|
| **Sample MVO** | `+9.31%` | `13.85%` | `0.71` | `-20.68%` | `-2.14%` | `41.2%` |
| **Bayes-Stein MVO** | `+9.00%` | `11.10%` | `0.83` | `-16.26%` | `-1.77%` | `37.7%` |
| **Black-Litterman MVO** | **`+9.54%`** | `7.60%` | **`1.24`** | `-10.81%` | `-1.18%` | `28.2%` |
| **Bayesian Posterior CVaR-95** | `+4.61%` | `3.95%` | `1.16` | **`-6.62%`** | **`-0.57%`** | **`14.8%`** |

![Bayesian Portfolio OOS](docs/figures/bayesian_portfolio_oos.svg)

### Metropolis-Hastings MCMC Stochastic Volatility (Real 10Y SPY)
- Persistence \(\phi = 0.9775\) (95% CI `[0.9626, 0.9895]`), vol-of-vol \(\sigma_\eta = 0.226\), \(\mu = -9.675\)
- Acceptance rate `31.8%`, `ESS(phi) = 50.3`

![MCMC Stochastic Volatility](docs/figures/mcmc_stochastic_volatility.svg)

## Quick Start

```bash
pip install -e ".[dev]"
ruff check src tests
pytest -v
bayeslab
```
