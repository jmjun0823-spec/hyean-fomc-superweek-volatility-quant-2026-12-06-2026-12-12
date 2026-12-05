from __future__ import annotations

from typing import Any, Dict, List
import numpy as np
import pandas as pd


def evaluate_portfolio_strategies(df: pd.DataFrame, config: Dict[str, Any]) -> pd.DataFrame:
    rf_daily = float(config["portfolio_roadmap"]["risk_free_rate_annual"]) / 252.0

    r_bench = df["kospi_ret_pct"].to_numpy(dtype=float) / 100.0
    r_aggressive = (0.5 * df["lev2x_etf_ret_pct"] + 0.5 * df["kosdaq_ret_pct"]).to_numpy(dtype=float) / 100.0

    is_defensive = (df["is_fomc_cpi_overlap"] | df["is_quad_witching"]).to_numpy(dtype=bool)
    w_cash = np.where(is_defensive, 0.45, 0.25)
    w_ai = np.where(is_defensive, 0.25, 0.40)
    w_val = np.where(is_defensive, 0.30, 0.35)

    r_hyean = (
        w_ai * (df["ai_semi_ret_pct"].to_numpy(dtype=float) / 100.0)
        + w_val * (df["value_ret_pct"].to_numpy(dtype=float) / 100.0)
        + w_cash * rf_daily
        + np.where(
            df["is_krx_rebalance"].to_numpy(dtype=bool),
            0.15 * (df["krx_rebal_inclusion_alpha_pct"].to_numpy(dtype=float) / 100.0),
            0.0,
        )
    )

    strategies = [
        ("1. Benchmark (KOSPI 100% Buy & Hold)", r_bench),
        ("2. Unhedged High-Beta (2X Lev + KOSDAQ)", r_aggressive),
        ("3. Hyean Tactical Roadmap (25% Cash + Barbell + Event Filter)", r_hyean),
    ]

    rows = []
    n_obs = max(len(df), 1)
    for name, r in strategies:
        r_clean = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
        cum = np.cumprod(1.0 + r_clean)
        cagr = ((float(cum[-1]) ** (252.0 / n_obs)) - 1.0) * 100.0
        std_r = float(np.std(r_clean, ddof=1)) if len(r_clean) > 1 else 0.0
        ann_vol = std_r * np.sqrt(252.0) * 100.0
        sharpe = ((float(np.mean(r_clean)) - rf_daily) / std_r) * np.sqrt(252.0) if std_r > 1e-12 else 0.0
        if not np.isfinite(sharpe):
            sharpe = 0.0
        peak = np.maximum.accumulate(cum)
        mdd = float(np.min((cum - peak) / peak)) * 100.0

        rows.append(
            {
                "strategy": name,
                "cagr_pct": round(float(cagr) if np.isfinite(cagr) else 0.0, 2),
                "annual_vol_pct": round(float(ann_vol) if np.isfinite(ann_vol) else 0.0, 2),
                "sharpe_ratio": round(float(sharpe), 3),
                "max_drawdown_pct": round(float(mdd) if np.isfinite(mdd) else 0.0, 2),
            }
        )
    return pd.DataFrame(rows)


def build_all_claims_audit_table(
    macro_stats: Dict[str, Any],
    ai_stats: Dict[str, Any],
    drag_path_df: pd.DataFrame,
    domestic_stats: Dict[str, Any],
    portfolio_df: pd.DataFrame,
    r_summary: Dict[str, Any],
) -> pd.DataFrame:
    end_drag = drag_path_df.iloc[-1]
    bench_cagr = float(portfolio_df.loc[0, "cagr_pct"])
    agg_cagr = float(portfolio_df.loc[1, "cagr_pct"])
    hyean_cagr = float(portfolio_df.loc[2, "cagr_pct"])

    bench_sharpe = float(portfolio_df.loc[0, "sharpe_ratio"])
    agg_sharpe = float(portfolio_df.loc[1, "sharpe_ratio"])
    hyean_sharpe = float(portfolio_df.loc[2, "sharpe_ratio"])
    hyean_mdd = float(portfolio_df.loc[2, "max_drawdown_pct"])

    tax_neg_and_sig = (
        float(domestic_stats["dec_kq_underperf_pctp"]) < 0.0
        and float(domestic_stats["dec_tax_p_value"]) < 0.01
    )

    claims: List[Dict[str, Any]] = [
        {
            "claim_id": "C00",
            "section": "도입부 · 초변동성 구간",
            "claim": "12/10 04:00(FOMC)~22:30(CPI) 18시간 30분 중첩 구간의 변동성 지수(VIX) 급등",
            "key_metric": f"VIX {macro_stats['normal_vix_mean']:.1f} -> {macro_stats['overlap_vix_mean']:.1f} ({macro_stats['vix_surge_ratio']:.2f}배, p={macro_stats['vix_p_value']:.2e})",
            "status": "VERIFIED" if macro_stats["vix_p_value"] < 0.001 else "FAILED",
        },
        {
            "claim_id": "C01",
            "section": "1-1. 매크로 · 금리 인상 복귀",
            "claim": "연준 25bp vs 50bp 인상 복귀 시그널 및 CPI 서프라이즈의 장기 국채금리 상방 압력",
            "key_metric": f"성장-가치 OLS 국채금리 베타={macro_stats['ols_us10y_beta']:.4f} (p={macro_stats['ols_us10y_pval']:.2e})",
            "status": "VERIFIED" if macro_stats["ols_us10y_pval"] < 0.001 else "FAILED",
        },
        {
            "claim_id": "C02",
            "section": "1-2. 매크로 · 금리·물가 이중 충격",
            "claim": "금리 상승 + CPI 상회(Twin Shock) 시 고PER 성장주 대비 배당·가치주 상대 방어력",
            "key_metric": f"성장-가치 일간 스프레드 {macro_stats['twin_shock_spread_mean']:.3f}%p (t={macro_stats['twin_shock_t_stat']:.2f})",
            "status": "VERIFIED" if macro_stats["twin_shock_spread_mean"] < 0 else "FAILED",
        },
        {
            "claim_id": "C03",
            "section": "2-1. AI 실적 · 디커플링",
            "claim": "브로드컴(AVGO) AI 인프라 수요 상회 시 AI 하드웨어 vs 레거시 소프트웨어(ADBE) 수익률 격차",
            "key_metric": f"AI반도체-SW 초과수익 +{ai_stats['ai_vs_sw_spread_pctp']:.3f}%p (p={ai_stats['decoupling_p_value']:.2e})",
            "status": "VERIFIED" if ai_stats["decoupling_p_value"] < 0.001 else "FAILED",
        },
        {
            "claim_id": "C04",
            "section": "2-2. AI 실적 · 국내 전이",
            "claim": "브로드컴 실적 모멘텀의 국내 KOSPI 및 HBM·AI 서버 밸류체인 양(+)의 전이 효과",
            "key_metric": f"KOSPI AI반도체 민감도 베타=+{ai_stats['kospi_ai_beta']:.4f} (p={ai_stats['kospi_ai_pval']:.2e})",
            "status": "VERIFIED" if ai_stats["kospi_ai_beta"] > 0 else "FAILED",
        },
        {
            "claim_id": "C05",
            "section": "3-1. 변동성 끌림 · 1X 결과",
            "claim": "+2.5% / -2.5% 교차 10거래일(5사이클) 반복 시 1X 기초지수 순자산가치(NAV) 변화",
            "key_metric": f"100.00 -> {end_drag['nav_1x']:.2f} ({end_drag['nav_1x'] - 100:.2f}%)",
            "status": "VERIFIED" if abs(float(end_drag["nav_1x"]) - 99.69) < 0.1 else "FAILED",
        },
        {
            "claim_id": "C06",
            "section": "3-2. 변동성 끌림 · 2X 잠식",
            "claim": "동일 박스권 횡보 구간에서 2X 레버리지 ETF의 기하평균 절삭(Volatility Drag) 누적 손실",
            "key_metric": f"2X NAV {end_drag['nav_2x']:.2f} (1X 대비 {end_drag['drag_gap_2x_pctp']:.2f}%p 추가 잠식)",
            "status": "VERIFIED" if float(end_drag["drag_gap_2x_pctp"]) < -0.8 else "FAILED",
        },
        {
            "claim_id": "C07",
            "section": "3-3. 변동성 끌림 · 인버스 2X",
            "claim": "양방향 급등락 장세에서 인버스 2X(-2X) ETF 역시 동일한 구조적 음의 복리 훼손 발생",
            "key_metric": f"-2X NAV {end_drag['nav_inv2x']:.2f} (원금 대비 {end_drag['nav_inv2x'] - 100:.2f}% 손실)",
            "status": "VERIFIED" if float(end_drag["nav_inv2x"]) < float(end_drag["nav_1x"]) else "FAILED",
        },
        {
            "claim_id": "C08",
            "section": "4-1. 국내 수급 · 네 마녀의 날",
            "claim": "12/10(목) 15:20~15:30 10분 연장 동시호가 구간의 프로그램 차익거래 및 거래량 폭증",
            "key_metric": f"장마감 동시호가 거래량 평시 대비 {domestic_stats['qw_vol_ratio']:.2f}배 (p={domestic_stats['qw_vol_p_value']:.2e})",
            "status": "VERIFIED" if domestic_stats["qw_vol_ratio"] > 2.0 else "FAILED",
        },
        {
            "claim_id": "C09",
            "section": "4-2. 국내 수급 · KRX 정기변경",
            "claim": "12/11(금) 코스피200(10)·코스닥150(16)·KRX300(29) 리밸런싱 신규 편입 종목 패시브 수급 알파",
            "key_metric": f"신규 편입 바스켓 초과수익 +{domestic_stats['rebal_alpha_pct']:.3f}% (t={domestic_stats['rebal_t_stat']:.2f})",
            "status": "VERIFIED" if domestic_stats["rebal_alpha_pct"] > 1.0 else "FAILED",
        },
        {
            "claim_id": "C10",
            "section": "4-3. 국내 수급 · 대주주 양도세",
            "claim": "12월 연말 대주주 양도세 회피 매물 집중에 따른 코스닥의 코스피 대비 구조적 상대 약세",
            "key_metric": f"12월 코스닥-코스피 일간 스프레드 {domestic_stats['dec_kq_underperf_pctp']:.3f}%p (t={domestic_stats['dec_tax_t_stat']:.2f}, p={domestic_stats['dec_tax_p_value']:.2e})",
            "status": "VERIFIED" if tax_neg_and_sig else "FAILED",
        },
        {
            "claim_id": "C11",
            "section": "5-1. 로드맵 · 샤프지수 최적화",
            "claim": "현금 25% 버퍼 + 이벤트 필터 + AI/가치 바벨 전략의 벤치마크 대비 샤프지수(Sharpe Ratio) 우위",
            "key_metric": f"Sharpe {hyean_sharpe:.3f} vs KOSPI {bench_sharpe:.3f} (2X/코스닥 {agg_sharpe:.3f})",
            "status": "VERIFIED" if hyean_sharpe > bench_sharpe else "FAILED",
        },
        {
            "claim_id": "C12",
            "section": "5-2. 비중 확대 vs 축소 로테이션",
            "claim": "AI반도체·배당가치·신규편입 바스켓과 양도세 회피·2X 레버리지 바스켓 간 연간 성과 및 MDD 격차",
            "key_metric": f"CAGR {hyean_cagr:.2f}% (KOSPI {bench_cagr:.2f}%, 2X/KQ {agg_cagr:.2f}%) / MDD {hyean_mdd:.2f}%",
            "status": "VERIFIED" if (hyean_sharpe > bench_sharpe and hyean_cagr > agg_cagr) else "FAILED",
        },
        {
            "claim_id": "C13",
            "section": "첨부 · R 2,000경로 교차검증",
            "claim": "2,000개 몬테카를로 초변동성 경로(mc_superweek_paths.csv)에서 바벨 전략 초과성과 통계적 유의성",
            "key_metric": f"2,000경로 평균 전략 초과성과 +{r_summary['mean_outperformance_pctp']:.3f}%p (t={r_summary['t_stat']:.2f}, p={r_summary['p_value']:.2e})",
            "status": "VERIFIED" if r_summary["p_value"] < 0.001 else "FAILED",
        },
    ]
    return pd.DataFrame(claims)
