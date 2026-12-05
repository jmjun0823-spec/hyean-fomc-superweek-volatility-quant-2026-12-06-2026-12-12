from __future__ import annotations

from typing import Any, Dict, Tuple
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm


def analyze_macro_twin_shock(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    [섹션 1] 연준 금리 인상 복귀(25bp vs 50bp) + CPI 이중 충격(Twin Shock) 및
    FOMC-CPI 24시간 내 초변동성 중첩 구간의 통계적 유의성을 검정합니다.
    """
    overlap = df[df["is_fomc_cpi_overlap"]]
    normal = df[~df["is_fomc_cpi_overlap"]]

    t_vix, p_vix = stats.ttest_ind(overlap["vix_level"], normal["vix_level"], equal_var=False)

    twin_shock = df[(df["us10y_delta_bp"] >= 5.0) & (df["cpi_surprise_pctp"] > 0)]
    t_spread, p_spread = stats.ttest_1samp(twin_shock["growth_minus_value_spread_pctp"], 0.0)

    X = sm.add_constant(df[["us10y_delta_bp", "cpi_surprise_pctp", "hawkish_shock_bp"]])
    y = df["growth_minus_value_spread_pctp"]
    ols_model = sm.OLS(y, X).fit()

    regime_table = pd.DataFrame(
        [
            {
                "regime": "Normal Trading Days",
                "days": len(normal),
                "mean_vix": round(float(normal["vix_level"].mean()), 2),
                "mean_us10y_delta_bp": round(float(normal["us10y_delta_bp"].mean()), 2),
                "mean_ndx_ret_pct": round(float(normal["ndx_ret_pct"].mean()), 3),
                "mean_value_ret_pct": round(float(normal["value_ret_pct"].mean()), 3),
                "growth_minus_value_pctp": round(float(normal["growth_minus_value_spread_pctp"].mean()), 3),
            },
            {
                "regime": "FOMC + CPI 18.5h Super-Overlap",
                "days": len(overlap),
                "mean_vix": round(float(overlap["vix_level"].mean()), 2),
                "mean_us10y_delta_bp": round(float(overlap["us10y_delta_bp"].mean()), 2),
                "mean_ndx_ret_pct": round(float(overlap["ndx_ret_pct"].mean()), 3),
                "mean_value_ret_pct": round(float(overlap["value_ret_pct"].mean()), 3),
                "growth_minus_value_pctp": round(float(overlap["growth_minus_value_spread_pctp"].mean()), 3),
            },
            {
                "regime": "Twin Shock (Rates Up + CPI Beat)",
                "days": len(twin_shock),
                "mean_vix": round(float(twin_shock["vix_level"].mean()), 2),
                "mean_us10y_delta_bp": round(float(twin_shock["us10y_delta_bp"].mean()), 2),
                "mean_ndx_ret_pct": round(float(twin_shock["ndx_ret_pct"].mean()), 3),
                "mean_value_ret_pct": round(float(twin_shock["value_ret_pct"].mean()), 3),
                "growth_minus_value_pctp": round(float(twin_shock["growth_minus_value_spread_pctp"].mean()), 3),
            },
        ]
    )

    stats_summary = {
        "overlap_vix_mean": float(overlap["vix_level"].mean()),
        "normal_vix_mean": float(normal["vix_level"].mean()),
        "vix_surge_ratio": float(overlap["vix_level"].mean() / normal["vix_level"].mean()),
        "vix_t_stat": float(t_vix),
        "vix_p_value": float(p_vix),
        "twin_shock_spread_mean": float(twin_shock["growth_minus_value_spread_pctp"].mean()),
        "twin_shock_t_stat": float(t_spread),
        "twin_shock_p_value": float(p_spread),
        "ols_r2": float(ols_model.rsquared),
        "ols_us10y_beta": float(ols_model.params["us10y_delta_bp"]),
        "ols_us10y_pval": float(ols_model.pvalues["us10y_delta_bp"]),
    }
    return regime_table, stats_summary


def analyze_ai_earnings_decoupling(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    [섹션 2] 어도비(ADBE) vs 브로드컴(AVGO) 실적 시차 및 AI 하드웨어(반도체/HBM) vs
    레거시 소프트웨어 간 수익률 디커플링을 검증합니다.
    """
    avgo_beat = df[df["avgo_earnings_surprise_pct"] > 0]
    decoupling_spread = avgo_beat["ai_semi_ret_pct"] - avgo_beat["legacy_sw_ret_pct"]
    t_stat, p_val = stats.ttest_1samp(decoupling_spread, 0.0)

    X = sm.add_constant(df[["ai_semi_ret_pct", "legacy_sw_ret_pct", "us10y_delta_bp"]])
    y = df["kospi_ret_pct"]
    model = sm.OLS(y, X).fit()

    summary_df = pd.DataFrame(
        [
            {
                "segment": "AI Hardware & Custom ASIC (AVGO / HBM)",
                "avgo_beat_day_ret_pct": round(float(avgo_beat["ai_semi_ret_pct"].mean()), 3),
                "full_period_cagr_pct": round(
                    float(((1 + df["ai_semi_ret_pct"] / 100).prod() ** (252 / len(df)) - 1) * 100), 2
                ),
                "kospi_ols_beta": round(float(model.params["ai_semi_ret_pct"]), 4),
                "kospi_ols_tstat": round(float(model.tvalues["ai_semi_ret_pct"]), 2),
            },
            {
                "segment": "Legacy Application Software (ADBE)",
                "avgo_beat_day_ret_pct": round(float(avgo_beat["legacy_sw_ret_pct"].mean()), 3),
                "full_period_cagr_pct": round(
                    float(((1 + df["legacy_sw_ret_pct"] / 100).prod() ** (252 / len(df)) - 1) * 100), 2
                ),
                "kospi_ols_beta": round(float(model.params["legacy_sw_ret_pct"]), 4),
                "kospi_ols_tstat": round(float(model.tvalues["legacy_sw_ret_pct"]), 2),
            },
        ]
    )

    metrics = {
        "avgo_beat_days": int(len(avgo_beat)),
        "ai_vs_sw_spread_pctp": float(decoupling_spread.mean()),
        "decoupling_t_stat": float(t_stat),
        "decoupling_p_value": float(p_val),
        "kospi_ai_beta": float(model.params["ai_semi_ret_pct"]),
        "kospi_ai_pval": float(model.pvalues["ai_semi_ret_pct"]),
    }
    return summary_df, metrics


def simulate_volatility_drag_matrix(config: Dict[str, Any], df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    [섹션 3] 기하평균 절삭 효과(Volatility Drag)를 검증합니다.
    """
    sim_cfg = config["volatility_drag_simulation"]
    swing = sim_cfg["daily_swing_pct"] / 100.0
    days = sim_cfg["alternating_days"]

    daily_returns = np.array([swing if i % 2 == 0 else -swing for i in range(days)])
    path_records = [
        {
            "day": 0,
            "underlying_daily_pct": 0.0,
            "nav_1x": 100.0,
            "nav_2x": 100.0,
            "nav_inv2x": 100.0,
            "drag_gap_2x_pctp": 0.0,
        }
    ]
    nav_1x, nav_2x, nav_inv2x = 100.0, 100.0, 100.0
    for d_idx, r in enumerate(daily_returns, start=1):
        nav_1x *= 1.0 + r
        nav_2x *= 1.0 + 2.0 * r
        nav_inv2x *= 1.0 - 2.0 * r
        path_records.append(
            {
                "day": d_idx,
                "underlying_daily_pct": round(r * 100, 2),
                "nav_1x": round(nav_1x, 4),
                "nav_2x": round(nav_2x, 4),
                "nav_inv2x": round(nav_inv2x, 4),
                "drag_gap_2x_pctp": round((nav_2x - nav_1x), 4),
            }
        )
    path_df = pd.DataFrame(path_records)

    stress_rows = []
    for s_pct in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
        s = s_pct / 100.0
        cycles = days // 2
        end_1x = ((1.0 - s**2) ** cycles - 1.0) * 100.0
        end_2x = ((1.0 - 4.0 * (s**2)) ** cycles - 1.0) * 100.0
        stress_rows.append(
            {
                "daily_swing_pct": s_pct,
                "cycles_10d": cycles,
                "cum_return_1x_pct": round(end_1x, 3),
                "cum_return_2x_pct": round(end_2x, 3),
                "extra_leverage_decay_pctp": round(end_2x - end_1x, 3),
            }
        )

    overlap_weeks = df[df["is_fomc_cpi_overlap"]]
    realized_2x_drag = float(
        (overlap_weeks["lev2x_etf_ret_pct"] - 2.0 * overlap_weeks["kospi_ret_pct"]).mean()
    )
    stress_df = pd.DataFrame(stress_rows)
    stress_df.attrs["realized_overlap_daily_cost_pctp"] = realized_2x_drag
    return path_df, stress_df


def analyze_domestic_supply_events(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    [섹션 4] 12/10 네 마녀의 날(15:20~15:30 10분 연장 동시호가), 12/11 KRX 정기변경
    (코스피200 10종목, 코스닥150 16종목, KRX300 29종목), 연말 대주주 양도세 회피 수급을 검정합니다.
    """
    qw = df[df["is_quad_witching"]]
    non_qw = df[~df["is_quad_witching"]]
    t_vol, p_vol = stats.ttest_ind(qw["closing_auction_vol_ratio"], non_qw["closing_auction_vol_ratio"], equal_var=False)

    rebal = df[df["is_krx_rebalance"]]
    t_reb, p_reb = stats.ttest_1samp(rebal["krx_rebal_inclusion_alpha_pct"], 0.0)

    dec_tax = df[df["is_dec_tax_selling"]]
    non_dec = df[~df["is_dec_tax_selling"]]
    kq_vs_kp_dec = dec_tax["kosdaq_ret_pct"] - dec_tax["kospi_ret_pct"]
    kq_vs_kp_other = non_dec["kosdaq_ret_pct"] - non_dec["kospi_ret_pct"]
    t_tax, p_tax = stats.ttest_ind(kq_vs_kp_dec, kq_vs_kp_other, equal_var=False)

    event_table = pd.DataFrame(
        [
            {
                "event_type": "Quadruple Witching (15:20~15:30 10m Auction)",
                "sample_days": int(len(qw)),
                "key_metric_name": "Closing Auction Volume Ratio (vs Normal)",
                "metric_value": round(float(qw["closing_auction_vol_ratio"].mean()), 2),
                "t_stat": round(float(t_vol), 2),
                "p_value": float(p_vol),
                "verified": bool(p_vol < 0.001),
            },
            {
                "event_type": "KRX Index Rebalancing (K200:10 / KQ150:16 / KRX300:29)",
                "sample_days": int(len(rebal)),
                "key_metric_name": "New Inclusion Basket Excess Return (%)",
                "metric_value": round(float(rebal["krx_rebal_inclusion_alpha_pct"].mean()), 3),
                "t_stat": round(float(t_reb), 2),
                "p_value": float(p_reb),
                "verified": bool(p_reb < 0.001),
            },
            {
                "event_type": "Year-End Major Shareholder Tax Selling (KOSDAQ)",
                "sample_days": int(len(dec_tax)),
                "key_metric_name": "KOSDAQ - KOSPI Daily Spread (%p)",
                "metric_value": round(float(kq_vs_kp_dec.mean()), 3),
                "t_stat": round(float(t_tax), 2),
                "p_value": float(p_tax),
                "verified": bool(p_tax < 0.001),
            },
        ]
    )

    metrics = {
        "qw_vol_ratio": float(qw["closing_auction_vol_ratio"].mean()),
        "qw_vol_t_stat": float(t_vol),
        "qw_vol_p_value": float(p_vol),
        "rebal_alpha_pct": float(rebal["krx_rebal_inclusion_alpha_pct"].mean()),
        "rebal_t_stat": float(t_reb),
        "rebal_p_value": float(p_reb),
        "dec_kq_underperf_pctp": float(kq_vs_kp_dec.mean()),
        "dec_tax_t_stat": float(t_tax),
        "dec_tax_p_value": float(p_tax),
    }
    return event_table, metrics
