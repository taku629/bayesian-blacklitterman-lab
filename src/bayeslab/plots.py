from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bayeslab.black_litterman import StrategySummary
from bayeslab.mcmc_sv import MCMCSVResult


def plot_portfolio_oos(
    dates: np.ndarray,
    summaries: list[StrategySummary],
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7))
    colors = ["#dc2626", "#2563eb", "#16a34a", "#7c3aed"]
    for s, c in zip(summaries, colors):
        ax1.plot(dates, s.equity, label=f"{s.name} (SR={s.sharpe:.2f})", color=c, lw=1.8)
    ax1.set_title("OOS Cumulative Wealth (Real 10Y Multi-Asset ETFs, 5 bps TC)")
    ax1.set_ylabel("Growth of $1")
    ax1.legend(fontsize=8.5)
    ax1.grid(alpha=0.3)

    names = [s.name.replace(" ", "\n") for s in summaries]
    x = np.arange(len(names))
    to = [s.avg_monthly_turnover * 100.0 for s in summaries]
    dd = [abs(s.max_dd) * 100.0 for s in summaries]
    w = 0.35
    ax2.bar(x - w / 2, to, width=w, label="Avg Monthly Turnover (%)", color="#2563eb")
    ax2.bar(x + w / 2, dd, width=w, label="Max Drawdown (%)", color="#f59e0b")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=8.5)
    ax2.set_title("Estimation-Error Stability: Turnover & Max Drawdown")
    ax2.set_ylabel("Percent (%)")
    ax2.legend(fontsize=8.5)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_mcmc_sv(dates: np.ndarray, res: MCMCSVResult, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.5))
    ax1.plot(dates, res.realized_ann_vol * 100.0, color="#94a3b8", lw=1.0, label="21D Realized Vol")
    ax1.plot(
        dates,
        res.filtered_ann_vol * 100.0,
        color="#2563eb",
        lw=1.6,
        label="MCMC SV Filtered Vol",
    )
    ax1.set_title("SPY Stochastic Volatility (MCMC Posterior Mean)")
    ax1.set_ylabel("Annualized Volatility (%)")
    ax1.legend(fontsize=8.5)
    ax1.grid(alpha=0.3)

    ax2.hist(res.phi_samples, bins=30, color="#7c3aed", alpha=0.75, edgecolor="white")
    phi_mean = float(np.mean(res.phi_samples))
    ax2.axvline(phi_mean, color="#dc2626", ls="--", lw=1.8, label=f"Mean φ = {phi_mean:.4f}")
    ax2.set_title(
        f"Posterior Persistence φ (Accept={res.acceptance_rate:.1%}, ESS={res.ess_phi:.0f})"
    )
    ax2.set_xlabel("AR(1) Persistence φ")
    ax2.set_ylabel("MCMC Draws")
    ax2.legend(fontsize=8.5)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
