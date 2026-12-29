from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog, minimize


@dataclass(frozen=True)
class BLPosterior:
    prior_pi: np.ndarray
    mu_post: np.ndarray
    sigma_post: np.ndarray


@dataclass(frozen=True)
class BayesSteinEstimate:
    mu_shrink: np.ndarray
    sigma_pred: np.ndarray
    shrinkage_phi: float


@dataclass(frozen=True)
class StrategySummary:
    name: str
    cagr: float
    ann_vol: float
    sharpe: float
    max_dd: float
    cvar_95_daily: float
    avg_monthly_turnover: float
    equity: np.ndarray


def black_litterman_posterior(
    sigma: np.ndarray,
    w_mkt: np.ndarray,
    p_mat: np.ndarray,
    q_vec: np.ndarray,
    omega: np.ndarray,
    risk_aversion: float = 2.5,
    tau: float = 0.05,
) -> BLPosterior:
    """Exact Black-Litterman posterior mean and predictive covariance."""
    n = sigma.shape[0]
    sigma_reg = sigma + 1e-8 * np.eye(n)
    pi = risk_aversion * (sigma_reg @ w_mkt)

    tau_sigma_inv = np.linalg.inv(tau * sigma_reg)
    omega_inv = np.linalg.inv(omega)
    post_prec = tau_sigma_inv + p_mat.T @ omega_inv @ p_mat
    post_cov_mu = np.linalg.inv(post_prec)

    mu_post = post_cov_mu @ (tau_sigma_inv @ pi + p_mat.T @ omega_inv @ q_vec)
    sigma_post = sigma_reg + post_cov_mu
    return BLPosterior(prior_pi=pi, mu_post=mu_post, sigma_post=sigma_post)


def bayes_stein_shrinkage(returns: np.ndarray) -> BayesSteinEstimate:
    """Jorion (1986) empirical-Bayes shrinkage of sample mean and predictive covariance."""
    t_obs, n = returns.shape
    mu_hat = returns.mean(axis=0)
    sigma_hat = np.cov(returns, rowvar=False, ddof=1)
    # Unbiased precision correction (T - N - 2) / (T - 1)
    scale = (t_obs - 1.0) / max(t_obs - n - 2.0, 1.0)
    sigma_u = sigma_hat * scale + 1e-8 * np.eye(n)
    sigma_inv = np.linalg.inv(sigma_u)

    ones = np.ones(n)
    w_min = (sigma_inv @ ones) / float(ones @ sigma_inv @ ones)
    mu_min = float(w_min @ mu_hat)

    diff = mu_hat - mu_min * ones
    quad = float(diff @ sigma_inv @ diff)
    phi = float((n + 2.0) / ((n + 2.0) + t_obs * max(quad, 1e-12)))
    phi = float(np.clip(phi, 0.0, 1.0))

    mu_shrink = (1.0 - phi) * mu_hat + phi * mu_min * ones

    lam = (n + 2.0) / max(quad, 1e-12)
    denom = float(ones @ sigma_inv @ ones)
    sigma_pred = sigma_u * (1.0 + 1.0 / (t_obs + lam)) + (
        lam / (t_obs * (t_obs + 1.0 + lam))
    ) * (np.outer(ones, ones) / denom)

    return BayesSteinEstimate(mu_shrink=mu_shrink, sigma_pred=sigma_pred, shrinkage_phi=phi)


def solve_mean_variance(
    mu: np.ndarray,
    sigma: np.ndarray,
    risk_aversion: float = 4.0,
    max_weight: float = 0.40,
) -> np.ndarray:
    """Long-only capped mean-variance quadratic optimizer."""
    n = len(mu)
    w0 = np.full(n, 1.0 / n)

    def obj(w: np.ndarray) -> float:
        return float(0.5 * risk_aversion * (w @ sigma @ w) - mu @ w)

    def grad(w: np.ndarray) -> np.ndarray:
        return risk_aversion * (sigma @ w) - mu

    res = minimize(
        obj,
        w0,
        jac=grad,
        method="SLSQP",
        bounds=[(0.0, max_weight)] * n,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-10, "maxiter": 200},
    )
    w = np.clip(res.x, 0.0, max_weight)
    return w / np.sum(w)


def solve_cvar_lp(
    scenarios: np.ndarray,
    alpha: float = 0.95,
    ret_weight: float = 0.25,
    max_weight: float = 0.40,
) -> np.ndarray:
    """Exact Rockafellar-Uryasev (2000) LP minimizing CVaR_alpha - ret_weight * E[r]."""
    s_cnt, n = scenarios.shape
    mu_s = scenarios.mean(axis=0)
    # Variables: [w_0..w_{n-1}, zeta, u_0..u_{s-1}]
    c = np.zeros(n + 1 + s_cnt, dtype=float)
    c[:n] = -ret_weight * mu_s
    c[n] = 1.0
    c[n + 1 :] = 1.0 / ((1.0 - alpha) * s_cnt)

    # Inequality: -r_k^T w - zeta - u_k <= 0  for each scenario k
    a_ub = np.zeros((s_cnt, n + 1 + s_cnt), dtype=float)
    a_ub[:, :n] = -scenarios
    a_ub[:, n] = -1.0
    a_ub[np.arange(s_cnt), n + 1 + np.arange(s_cnt)] = -1.0
    b_ub = np.zeros(s_cnt, dtype=float)

    # Equality: sum(w) = 1
    a_eq = np.zeros((1, n + 1 + s_cnt), dtype=float)
    a_eq[0, :n] = 1.0
    b_eq = np.array([1.0], dtype=float)

    bounds = [(0.0, max_weight)] * n + [(None, None)] + [(0.0, None)] * s_cnt
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        return np.full(n, 1.0 / n)
    w = np.clip(res.x[:n], 0.0, max_weight)
    return w / np.sum(w)


def _summarize(name: str, daily_rets: np.ndarray, turnovers: list[float]) -> StrategySummary:
    eq = np.cumprod(1.0 + daily_rets)
    n_days = len(daily_rets)
    cagr = float(eq[-1] ** (252.0 / n_days) - 1.0)
    ann_vol = float(np.std(daily_rets, ddof=1) * np.sqrt(252.0))
    sharpe = float((np.mean(daily_rets) * 252.0) / max(ann_vol, 1e-12))
    peaks = np.maximum.accumulate(eq)
    max_dd = float(np.min(eq / peaks - 1.0))
    q05 = float(np.quantile(daily_rets, 0.05))
    cvar_95 = float(np.mean(daily_rets[daily_rets <= q05]))
    avg_to = float(np.mean(turnovers)) if turnovers else 0.0
    return StrategySummary(
        name=name,
        cagr=cagr,
        ann_vol=ann_vol,
        sharpe=sharpe,
        max_dd=max_dd,
        cvar_95_daily=cvar_95,
        avg_monthly_turnover=avg_to,
        equity=eq,
    )


def run_bayesian_portfolio_backtest(
    returns: np.ndarray,
    asset_names: list[str],
    lookback: int = 252,
    rebalance_freq: int = 21,
    tc_bps: float = 5.0,
    seed: int = 42,
) -> list[StrategySummary]:
    """Causal rolling OOS comparison: Sample MVO, Bayes-Stein, Black-Litterman & Posterior CVaR."""
    rng = np.random.default_rng(seed)
    t_total, n = returns.shape
    w_mkt = np.full(n, 1.0 / n)

    methods = [
        "Sample MVO",
        "Bayes-Stein MVO",
        "Black-Litterman MVO",
        "Bayesian Posterior CVaR-95",
    ]
    weights = {m: w_mkt.copy() for m in methods}
    rets_map = {m: [] for m in methods}
    to_map: dict[str, list[float]] = {m: [] for m in methods}

    # Build relative views matrix P: (SPY vs EEM), (GLD vs DBC), (IEF vs TLT)
    idx = {name: i for i, name in enumerate(asset_names)}
    p_mat = np.zeros((3, n), dtype=float)
    p_mat[0, idx["SPY"]] = 1.0
    p_mat[0, idx["EEM"]] = -1.0
    p_mat[1, idx["GLD"]] = 1.0
    p_mat[1, idx["DBC"]] = -1.0
    p_mat[2, idx["IEF"]] = 1.0
    p_mat[2, idx["TLT"]] = -1.0

    for t in range(lookback, t_total):
        if (t - lookback) % rebalance_freq == 0:
            win = returns[t - lookback : t]
            mu_s = win.mean(axis=0) * 252.0
            sig_s = np.cov(win, rowvar=False, ddof=1) * 252.0 + 1e-6 * np.eye(n)

            # 1. Sample MVO
            w_new_mvo = solve_mean_variance(mu_s, sig_s, risk_aversion=3.0, max_weight=0.50)

            # 2. Bayes-Stein Shrinkage MVO
            bs = bayes_stein_shrinkage(win)
            w_new_bs = solve_mean_variance(
                bs.mu_shrink * 252.0, bs.sigma_pred * 252.0, risk_aversion=4.0, max_weight=0.40
            )

            # 3. Black-Litterman with causal 6M-1Y relative momentum views
            mom_view = np.clip((p_mat @ mu_s) * 0.35, -0.06, 0.06)
            omega = np.diag(np.diag(p_mat @ (0.05 * sig_s) @ p_mat.T)) + 1e-6 * np.eye(3)
            bl = black_litterman_posterior(
                sig_s, w_mkt, p_mat, mom_view, omega, risk_aversion=2.5, tau=0.05
            )
            w_new_bl = solve_mean_variance(
                bl.mu_post, bl.sigma_post, risk_aversion=4.0, max_weight=0.40
            )

            # 4. Bayesian Posterior Predictive CVaR-95 Optimizer
            mu_d = bl.mu_post / 252.0
            sig_d = bl.sigma_post / 252.0
            scenarios = rng.multivariate_normal(mu_d, sig_d, size=400)
            w_new_cvar = solve_cvar_lp(scenarios, alpha=0.95, ret_weight=0.25, max_weight=0.35)

            new_w = {
                "Sample MVO": w_new_mvo,
                "Bayes-Stein MVO": w_new_bs,
                "Black-Litterman MVO": w_new_bl,
                "Bayesian Posterior CVaR-95": w_new_cvar,
            }
            for m in methods:
                to = float(np.sum(np.abs(new_w[m] - weights[m])))
                to_map[m].append(to)
                weights[m] = new_w[m]
                tc = to * (tc_bps / 10_000.0)
                rets_map[m].append(float(weights[m] @ returns[t]) - tc)
        else:
            for m in methods:
                rets_map[m].append(float(weights[m] @ returns[t]))

    return [_summarize(m, np.array(rets_map[m], dtype=float), to_map[m]) for m in methods]
