from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from bayeslab.black_litterman import run_bayesian_portfolio_backtest
from bayeslab.mcmc_sv import run_mcmc_stochastic_volatility
from bayeslab.plots import plot_mcmc_sv, plot_portfolio_oos


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    df = pd.read_csv(root / "data" / "macro_etf_returns.csv", parse_dates=["date"])
    assets = [c for c in df.columns if c != "date"]
    rets = df[assets].to_numpy(dtype=float)
    dates = df["date"].to_numpy()

    lookback = 252
    summaries = run_bayesian_portfolio_backtest(rets, assets, lookback=lookback)
    print("=== Bayesian vs Sample Portfolio OOS Backtest (Real 10Y 8-ETF, 5 bps TC) ===")
    for s in summaries:
        print(
            f"{s.name:<28} CAGR={s.cagr*100:+6.2f}%  Vol={s.ann_vol*100:5.2f}%  "
            f"Sharpe={s.sharpe:5.2f}  MaxDD={s.max_dd*100:6.2f}%  "
            f"CVaR95={s.cvar_95_daily*100:6.2f}%  MonthlyTO={s.avg_monthly_turnover*100:5.1f}%"
        )

    spy_rets = df["SPY"].to_numpy(dtype=float)
    sv = run_mcmc_stochastic_volatility(spy_rets, n_draws=1200, burn_in=400, seed=42)
    print("\n=== Metropolis-Hastings MCMC Stochastic Volatility (Real 10Y SPY) ===")
    print(
        f"mu={np.mean(sv.mu_samples):.3f}  phi={np.mean(sv.phi_samples):.4f} "
        f"[{np.quantile(sv.phi_samples, 0.025):.4f}, {np.quantile(sv.phi_samples, 0.975):.4f}]  "
        f"sigma_eta={np.mean(sv.sigma_eta_samples):.3f}  "
        f"accept={sv.acceptance_rate:.1%}  ESS(phi)={sv.ess_phi:.1f}"
    )

    fig_dir = root / "docs" / "figures"
    plot_portfolio_oos(dates[lookback:], summaries, fig_dir / "bayesian_portfolio_oos.svg")
    plot_mcmc_sv(dates, sv, fig_dir / "mcmc_stochastic_volatility.svg")

    out_json = root / "results" / "summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "portfolio_oos": [
            {
                "name": s.name,
                "cagr": round(s.cagr, 5),
                "ann_vol": round(s.ann_vol, 5),
                "sharpe": round(s.sharpe, 4),
                "max_dd": round(s.max_dd, 5),
                "cvar_95_daily": round(s.cvar_95_daily, 6),
                "avg_monthly_turnover": round(s.avg_monthly_turnover, 5),
            }
            for s in summaries
        ],
        "mcmc_sv": {
            "mu_mean": round(float(np.mean(sv.mu_samples)), 4),
            "phi_mean": round(float(np.mean(sv.phi_samples)), 4),
            "sigma_eta_mean": round(float(np.mean(sv.sigma_eta_samples)), 4),
            "acceptance_rate": round(sv.acceptance_rate, 4),
            "ess_phi": round(sv.ess_phi, 1),
        },
    }
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved figures to {fig_dir} and summary to {out_json}")


if __name__ == "__main__":
    main()
