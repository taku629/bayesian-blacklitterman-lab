from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from bayeslab.black_litterman import (
    bayes_stein_shrinkage,
    black_litterman_posterior,
    run_bayesian_portfolio_backtest,
    solve_cvar_lp,
)
from bayeslab.mcmc_sv import run_mcmc_stochastic_volatility, run_multichain_mcmc_sv


def test_black_litterman_limiting_behavior() -> None:
    sigma = np.array([[0.04, 0.01], [0.01, 0.09]])
    w_mkt = np.array([0.6, 0.4])
    p_mat = np.array([[1.0, -1.0]])
    q_vec = np.array([0.05])

    # Uninformative view (huge Omega) -> posterior equals equilibrium prior Pi
    bl_weak = black_litterman_posterior(sigma, w_mkt, p_mat, q_vec, np.array([[1e8]]))
    assert np.allclose(bl_weak.mu_post, bl_weak.prior_pi, atol=1e-6)

    # Strong view (tiny Omega) -> posterior spread matches view Q
    bl_strong = black_litterman_posterior(sigma, w_mkt, p_mat, q_vec, np.array([[1e-9]]))
    assert abs(float((p_mat @ bl_strong.mu_post)[0]) - 0.05) < 1e-4


def test_bayes_stein_and_cvar_lp() -> None:
    rng = np.random.default_rng(7)
    rets = rng.normal(0.0003, 0.01, size=(252, 5))
    bs = bayes_stein_shrinkage(rets)
    assert 0.0 < bs.shrinkage_phi < 1.0
    assert bs.sigma_pred.shape == (5, 5)

    w = solve_cvar_lp(rets, alpha=0.95, ret_weight=0.2, max_weight=0.4)
    assert abs(float(np.sum(w)) - 1.0) < 1e-6
    assert np.all(w >= -1e-8) and np.all(w <= 0.4 + 1e-6)


def test_real_etf_bayesian_oos_and_mcmc_sv() -> None:
    root = Path(__file__).resolve().parents[1]
    df = pd.read_csv(root / "data" / "macro_etf_returns.csv")
    assets = [c for c in df.columns if c != "date"]
    rets = df[assets].to_numpy(dtype=float)

    summaries = run_bayesian_portfolio_backtest(rets, assets, lookback=252)
    by_name = {s.name: s for s in summaries}

    # Black-Litterman must materially reduce turnover and drawdown while beating Sample MVO Sharpe
    assert by_name["Black-Litterman MVO"].avg_monthly_turnover < (
        0.75 * by_name["Sample MVO"].avg_monthly_turnover
    )
    assert by_name["Black-Litterman MVO"].sharpe > by_name["Sample MVO"].sharpe + 0.3
    assert by_name["Bayesian Posterior CVaR-95"].sharpe > by_name["Sample MVO"].sharpe

    sv = run_mcmc_stochastic_volatility(df["SPY"].to_numpy(dtype=float), n_draws=600, burn_in=200)
    assert 0.85 < float(np.mean(sv.phi_samples)) < 0.999
    assert 0.05 < sv.acceptance_rate < 0.80
    assert sv.ess_phi > 15.0


def test_multichain_mcmc_split_rhat_convergence() -> None:
    root = Path(__file__).resolve().parents[1]
    df = pd.read_csv(root / "data" / "macro_etf_returns.csv")
    spy = df["SPY"].to_numpy(dtype=float)

    diag = run_multichain_mcmc_sv(spy, n_chains=3, n_draws=600, burn_in=250)
    assert diag.rhat_mu < 1.10
    assert diag.rhat_phi < 1.10
    assert diag.rhat_sigma_eta < 1.10
    assert diag.pooled_ess_phi > 45.0
