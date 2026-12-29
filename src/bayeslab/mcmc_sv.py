from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MCMCSVResult:
    mu_samples: np.ndarray
    phi_samples: np.ndarray
    sigma_eta_samples: np.ndarray
    acceptance_rate: float
    ess_phi: float
    filtered_ann_vol: np.ndarray
    realized_ann_vol: np.ndarray


def _log_likelihood_sv_filter(
    returns: np.ndarray, mu: float, phi: float, sigma_eta: float
) -> tuple[float, np.ndarray]:
    """Deterministic log-volatility filter via quasi-Kalman update on log(r_t^2 + eps)."""
    # Exact log chi-square(1) moments: E[log(eps^2)] = -1.27036, Var[log(eps^2)] = pi^2 / 2
    y = np.log(returns * returns + 1e-10) + 1.2703628454614782
    r_obs = (np.pi * np.pi) / 2.0
    q_proc = sigma_eta * sigma_eta

    t_len = len(returns)
    h_filt = np.empty(t_len, dtype=float)
    h_pred = mu
    p_pred = q_proc / max(1.0 - phi * phi, 1e-4)
    ll = 0.0

    for t in range(t_len):
        s_t = p_pred + r_obs
        v_t = y[t] - h_pred
        ll += -0.5 * (np.log(2.0 * np.pi * s_t) + (v_t * v_t) / s_t)
        k_t = p_pred / s_t
        h_upd = h_pred + k_t * v_t
        p_upd = (1.0 - k_t) * p_pred
        h_filt[t] = h_upd
        h_pred = mu + phi * (h_upd - mu)
        p_pred = phi * phi * p_upd + q_proc

    return float(ll), h_filt


def _log_prior(mu: float, phi: float, sigma_eta: float) -> float:
    if not (0.50 < phi < 0.999 and 0.01 < sigma_eta < 1.5 and -16.0 < mu < -2.0):
        return -np.inf
    # Weakly informative priors: mu ~ N(-9, 3^2), phi ~ Beta(20, 1.5), sigma_eta ~ HalfNormal(0.3)
    lp_mu = -0.5 * ((mu + 9.0) / 3.0) ** 2
    lp_phi = 19.0 * np.log(phi) + 0.5 * np.log(1.0 - phi)
    lp_sig = -0.5 * (sigma_eta / 0.30) ** 2
    return float(lp_mu + lp_phi + lp_sig)


def _ess(x: np.ndarray) -> float:
    n = len(x)
    xc = x - np.mean(x)
    var = float(np.dot(xc, xc) / n)
    if var <= 1e-15:
        return 1.0
    max_lag = min(100, n // 4)
    tau = 1.0
    for k in range(1, max_lag):
        acf = float(np.dot(xc[:-k], xc[k:]) / (n * var))
        if acf <= 0.0:
            break
        tau += 2.0 * acf
    return float(n / max(tau, 1.0))


def run_mcmc_stochastic_volatility(
    returns: np.ndarray,
    n_draws: int = 1200,
    burn_in: int = 400,
    seed: int = 42,
) -> MCMCSVResult:
    """Metropolis-Hastings MCMC estimation of the Stochastic Volatility model."""
    rng = np.random.default_rng(seed)
    mu_cur = float(np.log(np.var(returns) + 1e-8))
    phi_cur = 0.96
    sig_cur = 0.20

    ll_cur, _ = _log_likelihood_sv_filter(returns, mu_cur, phi_cur, sig_cur)
    lp_cur = _log_prior(mu_cur, phi_cur, sig_cur)
    post_cur = ll_cur + lp_cur

    total_steps = n_draws + burn_in
    mu_s = np.empty(n_draws, dtype=float)
    phi_s = np.empty(n_draws, dtype=float)
    sig_s = np.empty(n_draws, dtype=float)
    accepted = 0

    for step in range(total_steps):
        mu_p = mu_cur + rng.normal(0.0, 0.12)
        phi_p = phi_cur + rng.normal(0.0, 0.012)
        sig_p = sig_cur + rng.normal(0.0, 0.025)

        lp_p = _log_prior(mu_p, phi_p, sig_p)
        if np.isfinite(lp_p):
            ll_p, _ = _log_likelihood_sv_filter(returns, mu_p, phi_p, sig_p)
            post_p = ll_p + lp_p
            if np.log(rng.random()) < (post_p - post_cur):
                mu_cur, phi_cur, sig_cur = mu_p, phi_p, sig_p
                post_cur = post_p
                accepted += 1

        if step >= burn_in:
            idx = step - burn_in
            mu_s[idx] = mu_cur
            phi_s[idx] = phi_cur
            sig_s[idx] = sig_cur

    _, h_filt = _log_likelihood_sv_filter(
        returns, float(np.mean(mu_s)), float(np.mean(phi_s)), float(np.mean(sig_s))
    )
    filtered_ann_vol = np.exp(0.5 * h_filt) * np.sqrt(252.0)

    # 21-day rolling realized annualized vol for visual comparison
    win = 21
    realized = np.full(len(returns), np.nan)
    for t in range(win, len(returns)):
        realized[t] = float(np.std(returns[t - win : t], ddof=1) * np.sqrt(252.0))
    realized[:win] = realized[win]

    return MCMCSVResult(
        mu_samples=mu_s,
        phi_samples=phi_s,
        sigma_eta_samples=sig_s,
        acceptance_rate=float(accepted / total_steps),
        ess_phi=_ess(phi_s),
        filtered_ann_vol=filtered_ann_vol,
        realized_ann_vol=realized,
    )


@dataclass(frozen=True)
class MultiChainDiagnostics:
    """Multi-chain MCMC convergence diagnostics (split Gelman-Rubin R-hat and pooled ESS)."""

    n_chains: int
    rhat_mu: float
    rhat_phi: float
    rhat_sigma_eta: float
    pooled_ess_phi: float


def compute_split_rhat(chains: list[np.ndarray]) -> float:
    """Computes split-chain Gelman-Rubin R-hat convergence statistic (target < 1.05)."""
    split_chains: list[np.ndarray] = []
    for c in chains:
        half = len(c) // 2
        if half < 2:
            raise ValueError("Each chain must have at least 4 draws for split R-hat")
        split_chains.append(c[:half])
        split_chains.append(c[half : 2 * half])

    m = len(split_chains)
    n = len(split_chains[0])
    means = np.array([float(np.mean(c)) for c in split_chains])
    variances = np.array([float(np.var(c, ddof=1)) for c in split_chains])

    w = float(np.mean(variances))
    b = float(n * np.var(means, ddof=1)) if m > 1 else 0.0
    if w <= 1e-15:
        return 1.0
    var_hat = ((n - 1.0) / n) * w + (1.0 / n) * b
    return float(np.sqrt(max(var_hat / w, 1.0)))


def run_multichain_mcmc_sv(
    returns: np.ndarray,
    n_chains: int = 3,
    n_draws: int = 800,
    burn_in: int = 300,
    base_seed: int = 42,
) -> MultiChainDiagnostics:
    """Runs independent MCMC chains and returns split R-hat and pooled ESS diagnostics."""
    results = [
        run_mcmc_stochastic_volatility(
            returns, n_draws=n_draws, burn_in=burn_in, seed=base_seed + 101 * k
        )
        for k in range(n_chains)
    ]
    return MultiChainDiagnostics(
        n_chains=n_chains,
        rhat_mu=compute_split_rhat([r.mu_samples for r in results]),
        rhat_phi=compute_split_rhat([r.phi_samples for r in results]),
        rhat_sigma_eta=compute_split_rhat([r.sigma_eta_samples for r in results]),
        pooled_ess_phi=float(sum(r.ess_phi for r in results)),
    )
