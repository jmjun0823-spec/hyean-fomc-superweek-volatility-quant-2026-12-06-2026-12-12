from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def render_all_verification_charts(
    df: pd.DataFrame,
    macro_table: pd.DataFrame,
    drag_path_df: pd.DataFrame,
    drag_stress_df: pd.DataFrame,
    domestic_table: pd.DataFrame,
    portfolio_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.unicode_minus"] = False

    # Chart 1: 장기 자산군 누적 성과(2010~2026) 및 FOMC+CPI 초변동성 VIX
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), gridspec_kw={"height_ratios": [2.2, 1]}, sharex=True)
    idx_ai = 100.0 * (1.0 + df["ai_semi_ret_pct"] / 100.0).cumprod()
    idx_val = 100.0 * (1.0 + df["value_ret_pct"] / 100.0).cumprod()
    idx_sw = 100.0 * (1.0 + df["legacy_sw_ret_pct"] / 100.0).cumprod()
    idx_kp = 100.0 * (1.0 + df["kospi_ret_pct"] / 100.0).cumprod()

    ax1.plot(df["date"], idx_ai, color="#b91c1c", lw=2.0, label="AI Hardware / HBM (AVGO Chain)")
    ax1.plot(df["date"], idx_val, color="#1d4ed8", lw=1.8, label="Dividend & Value Defense")
    ax1.plot(df["date"], idx_sw, color="#047857", lw=1.6, label="Legacy Software (ADBE Chain)")
    ax1.plot(df["date"], idx_kp, color="#4b5563", lw=1.4, ls="--", label="KOSPI Benchmark")
    ax1.set_yscale("log")
    ax1.set_ylabel("Cumulative Index (Log Scale, 2010=100)")
    ax1.set_title("Chart 1: Long-Term AI Hardware vs Software Decoupling & Macro Regime (2010-2026)", fontsize=13, fontweight="bold")
    ax1.grid(True, ls="--", alpha=0.4)
    ax1.legend(loc="upper left")

    ax2.plot(df["date"], df["vix_level"], color="#d97706", lw=0.8, alpha=0.8, label="Market Volatility (VIX)")
    overlap = df[df["is_fomc_cpi_overlap"]]
    ax2.scatter(overlap["date"], overlap["vix_level"], color="#dc2626", s=26, zorder=5, label="FOMC + CPI 18.5h Super-Overlap")
    ax2.set_ylabel("VIX Level")
    ax2.grid(True, ls="--", alpha=0.4)
    ax2.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(output_dir / "chart_1_macro_ai_decoupling_2010_2026.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Chart 2: 매크로 금리·물가 이중 충격(Twin Shock) 및 국내 수급 이벤트
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    regimes = ["Normal Days", "FOMC+CPI\n18.5h Overlap", "Twin Shock\n(Rate+CPI)"]
    ndx_means = np.nan_to_num(macro_table["mean_ndx_ret_pct"].to_numpy(dtype=float), nan=0.0)
    val_means = np.nan_to_num(macro_table["mean_value_ret_pct"].to_numpy(dtype=float), nan=0.0)
    x = np.arange(len(regimes))
    w = 0.35

    ax1.bar(x - w / 2, ndx_means, width=w, color="#dc2626", label="High-PER Growth (NDX)")
    ax1.bar(x + w / 2, val_means, width=w, color="#1d4ed8", label="High-Dividend Value")
    ax1.axhline(0, color="black", lw=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(regimes)
    ax1.set_ylabel("Mean Daily Return (%)")
    ax1.set_title("Chart 2A: Growth vs Value under Twin Shock", fontsize=12, fontweight="bold")
    ax1.grid(axis="y", ls="--", alpha=0.4)
    ax1.legend()

    ev_labels = [
        "Quad Witching\nClosing Vol (x)",
        "KRX Rebal\nNew Inclusion (%)",
        "Dec Tax Selling\nKQ-KP Spread (%p)",
    ]
    ev_vals = np.nan_to_num(domestic_table["metric_value"].to_numpy(dtype=float), nan=0.0)
    colors = ["#7c3aed", "#059669", "#dc2626"]
    bars = ax2.bar(ev_labels, ev_vals, color=colors, width=0.48)
    ax2.axhline(0, color="black", lw=0.9)
    ax2.set_title("Chart 2B: Domestic Dec Supply & Rebalancing Anomalies", fontsize=12, fontweight="bold")
    ax2.grid(axis="y", ls="--", alpha=0.4)
    for bar, v in zip(bars, ev_vals):
        va = "bottom" if v >= 0 else "top"
        offset = 0.08 if v >= 0 else -0.08
        ax2.text(bar.get_x() + bar.get_width() / 2, v + offset, f"{v:+.2f}", ha="center", va=va, fontweight="bold")

    fig.tight_layout()
    fig.savefig(output_dir / "chart_2_twin_shock_and_krx_events.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Chart 3: 변동성 끌림(Volatility Drag) 1X vs 2X vs -2X 정량 검증
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    ax1.plot(drag_path_df["day"], drag_path_df["nav_1x"], marker="o", lw=2.2, color="#111827", label="1X Underlying Index")
    ax1.plot(drag_path_df["day"], drag_path_df["nav_2x"], marker="s", lw=2.2, color="#dc2626", label="2X Leverage ETF (Volatility Drag)")
    ax1.plot(drag_path_df["day"], drag_path_df["nav_inv2x"], marker="^", lw=2.0, ls="--", color="#2563eb", label="-2X Inverse ETF (Volatility Drag)")
    ax1.set_xlabel("Alternating Trading Days (+2.5% / -2.5% Swing)")
    ax1.set_ylabel("Net Asset Value (Start = 100)")
    ax1.set_title("Chart 3A: NAV Decay in ±2.5% Whipsaw Regime", fontsize=12, fontweight="bold")
    ax1.grid(True, ls="--", alpha=0.4)
    ax1.legend()

    decays = np.nan_to_num(drag_stress_df["extra_leverage_decay_pctp"].to_numpy(dtype=float), nan=0.0)
    bars3 = ax2.bar(
        drag_stress_df["daily_swing_pct"].astype(str) + "%",
        decays,
        color="#b91c1c",
        width=0.52,
    )
    ax2.set_xlabel("Daily Alternating Swing Amplitude (±%)")
    ax2.set_ylabel("Extra 2X Decay vs 1X after 10 Days (%p)")
    ax2.set_title("Chart 3B: Non-Linear Volatility Drag by Swing Size", fontsize=12, fontweight="bold")
    ax2.grid(axis="y", ls="--", alpha=0.4)
    min_d = float(np.min(decays)) if len(decays) > 0 else -2.5
    ax2.set_ylim(min_d * 1.18, 0.15)
    for bar, val in zip(bars3, decays):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val - 0.04,
            f"{val:.2f}%p",
            ha="center",
            va="top",
            color="#111827",
            fontweight="bold",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(output_dir / "chart_3_volatility_drag_verification.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Chart 4: 데이터 기반 12월 2주차 실전 포트폴리오 전략 샤프지수 비교
    fig, ax = plt.subplots(figsize=(13.5, 5.2))
    y_pos = np.arange(len(portfolio_df))
    sharpes = np.nan_to_num(portfolio_df["sharpe_ratio"].to_numpy(dtype=float), nan=0.0, posinf=1.0, neginf=-1.0)
    cagrs = np.nan_to_num(portfolio_df["cagr_pct"].to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    mdds = np.nan_to_num(portfolio_df["max_drawdown_pct"].to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    bar_colors = ["#6b7280", "#dc2626", "#059669"]

    bars = ax.barh(y_pos, sharpes, color=bar_colors, height=0.52)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(portfolio_df["strategy"], fontweight="bold")
    ax.invert_yaxis()

    max_s = float(np.max(sharpes)) if len(sharpes) > 0 else 0.0
    min_s = float(np.min(sharpes)) if len(sharpes) > 0 else 0.0
    left_lim = min(-0.2, min_s * 1.4)
    right_lim = max(1.8, max_s * 1.85)
    ax.set_xlim(left_lim, right_lim)

    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Annualized Sharpe Ratio (Risk-Adjusted Return)")
    ax.set_title("Chart 4: Tactical Roadmap Risk-Adjusted Performance (2010-2026 Backtest)", fontsize=12.5, fontweight="bold")
    ax.grid(axis="x", ls="--", alpha=0.4)

    for bar, sh, cg, md in zip(bars, sharpes, cagrs, mdds):
        x_text = sh + 0.04 if sh >= 0 else 0.04
        ax.text(
            x_text,
            bar.get_y() + bar.get_height() / 2,
            f"Sharpe {sh:.3f} | CAGR {cg:+.2f}% | MDD {md:.2f}%",
            va="center",
            ha="left",
            fontweight="bold",
            fontsize=9.5,
        )

    fig.tight_layout()
    fig.savefig(output_dir / "chart_4_portfolio_sharpe_roadmap.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
