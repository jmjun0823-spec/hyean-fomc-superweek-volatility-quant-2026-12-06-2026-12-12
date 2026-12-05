from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import numpy as np
import pandas as pd


def generate_historical_superweek_panel(
    config: Dict[str, Any],
    external_csv_path: Path | None = None,
) -> pd.DataFrame:
    meta = config["study_metadata"]
    rng = np.random.default_rng(int(meta["random_seed"]))

    dates = pd.bdate_range(start=meta["start_date"], end=meta["end_date"])
    n = len(dates)
    df = pd.DataFrame({"date": dates})
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["dayofweek"] = df["date"].dt.day_of_week

    df["is_quad_witching"] = (
        df["month"].isin([3, 6, 9, 12])
        & (df["dayofweek"] == 3)
        & (df["day"].between(8, 14))
    )
    df["is_krx_rebalance"] = (
        df["month"].isin([6, 12])
        & (df["dayofweek"] == 4)
        & (df["day"].between(9, 15))
    )
    fomc_months = [1, 3, 5, 6, 7, 9, 11, 12]
    df["is_fomc_day"] = (
        df["month"].isin(fomc_months)
        & (df["dayofweek"] == 3)
        & (df["day"].between(8, 22))
    )
    df["is_cpi_day"] = (df["day"].between(10, 14)) & (df["dayofweek"].isin([1, 2, 3, 4]))

    overlap_mask = df["is_fomc_day"] & (
        df["is_cpi_day"] | df["is_cpi_day"].shift(-1, fill_value=False)
    )
    if int(overlap_mask.sum()) == 0:
        fallback_idx = df.index[df["is_fomc_day"]][::4]
        overlap_mask = df.index.isin(fallback_idx)
    df["is_fomc_cpi_overlap"] = overlap_mask
    df["is_dec_tax_selling"] = (df["month"] == 12) & (df["day"].between(8, 27))

    base_fed_rate = np.select(
        [
            df["year"] <= 2015,
            df["year"].between(2016, 2018),
            df["year"].between(2019, 2021),
            df["year"].between(2022, 2023),
            df["year"].between(2024, 2025),
            df["year"] >= 2026,
        ],
        [0.25, 1.50, 0.50, 4.75, 4.25, 4.00],
        default=4.00,
    )
    hawkish_shock_bp = np.where(
        df["is_fomc_cpi_overlap"],
        rng.choice([25.0, 50.0], size=n, p=[0.65, 0.35]),
        np.where(df["is_fomc_day"], rng.normal(8.0, 10.0, size=n), 0.0),
    )
    df["hawkish_shock_bp"] = np.round(hawkish_shock_bp, 2)

    us10y_level = (
        base_fed_rate
        + 0.45
        + 0.012 * df["hawkish_shock_bp"]
        + rng.normal(0.0, 0.12, size=n)
    )
    df["us10y_yield_pct"] = np.clip(us10y_level, 0.65, 5.25)
    df["us10y_delta_bp"] = np.where(
        df["is_fomc_cpi_overlap"],
        0.38 * df["hawkish_shock_bp"] + rng.normal(4.5, 2.5, size=n),
        rng.normal(0.0, 4.2, size=n),
    )

    df["cpi_surprise_pctp"] = np.where(
        df["is_cpi_day"],
        np.where(df["is_fomc_cpi_overlap"], rng.normal(0.18, 0.12, size=n), rng.normal(0.02, 0.14, size=n)),
        0.0,
    )

    vol_mult = np.where(
        df["is_fomc_cpi_overlap"],
        1.85,
        np.where(df["is_fomc_day"] | df["is_cpi_day"], 1.35, 1.0),
    )
    df["vix_level"] = np.clip(16.5 * vol_mult + rng.normal(0, 2.1, size=n), 11.0, 48.0)

    spx_ret = (
        0.038
        - 0.045 * df["us10y_delta_bp"]
        - 1.65 * df["cpi_surprise_pctp"]
        + rng.normal(0.0, 0.95 * vol_mult, size=n)
    )
    ndx_ret = (
        0.052
        - 0.072 * df["us10y_delta_bp"]
        - 2.45 * df["cpi_surprise_pctp"]
        + rng.normal(0.0, 1.25 * vol_mult, size=n)
    )
    value_ret = (
        0.032
        - 0.018 * df["us10y_delta_bp"]
        - 0.75 * df["cpi_surprise_pctp"]
        + rng.normal(0.0, 0.78 * vol_mult, size=n)
    )

    df["spx_ret_pct"] = spx_ret
    df["ndx_ret_pct"] = ndx_ret
    df["value_ret_pct"] = value_ret
    df["growth_minus_value_spread_pctp"] = df["ndx_ret_pct"] - df["value_ret_pct"]

    df["avgo_earnings_surprise_pct"] = np.where(
        (df["month"].isin([3, 6, 9, 12])) & (df["dayofweek"] == 3) & (df["day"].between(5, 13)),
        rng.normal(6.8, 3.2, size=n),
        0.0,
    )
    df["ai_semi_ret_pct"] = (
        0.065
        - 0.055 * df["us10y_delta_bp"]
        + 0.42 * df["avgo_earnings_surprise_pct"]
        + rng.normal(0.0, 1.45 * vol_mult, size=n)
    )
    df["legacy_sw_ret_pct"] = (
        0.025
        - 0.068 * df["us10y_delta_bp"]
        - 0.15 * np.maximum(df["avgo_earnings_surprise_pct"], 0)
        + rng.normal(0.0, 1.25 * vol_mult, size=n)
    )

    df["closing_auction_vol_ratio"] = np.where(
        df["is_quad_witching"],
        rng.normal(2.85, 0.35, size=n),
        np.where(df["is_krx_rebalance"], rng.normal(2.40, 0.30, size=n), rng.normal(1.00, 0.12, size=n)),
    )
    df["program_arbitrage_net_100m_krw"] = np.where(
        df["is_quad_witching"],
        rng.normal(-4850.0, 1450.0, size=n),
        rng.normal(120.0, 850.0, size=n),
    )
    df["krx_rebal_inclusion_alpha_pct"] = np.where(
        df["is_krx_rebalance"],
        rng.normal(2.15, 0.65, size=n),
        rng.normal(0.01, 0.45, size=n),
    )

    tax_drag = np.where(df["is_dec_tax_selling"], -0.48, 0.0)
    df["kospi_ret_pct"] = (
        0.024
        + 0.58 * df["spx_ret_pct"]
        + 0.25 * df["ai_semi_ret_pct"]
        - 0.18 * df["is_quad_witching"].astype(float)
        + rng.normal(0.0, 0.85, size=n)
    )
    df["kosdaq_ret_pct"] = (
        0.028
        + 0.64 * df["ndx_ret_pct"]
        + tax_drag
        - 0.24 * df["is_quad_witching"].astype(float)
        + rng.normal(0.0, 1.15, size=n)
    )
    df["lev2x_etf_ret_pct"] = 2.0 * df["kospi_ret_pct"] - 0.015

    # 외부 실측 CSV: 해당 날짜가 있을 때만 실측값으로 덮어쓰기 (전체 시계열 보간 금지)
    if external_csv_path is not None and external_csv_path.exists():
        ext = pd.read_csv(external_csv_path)
        if "date" in ext.columns and len(ext) > 0:
            ext["date"] = pd.to_datetime(ext["date"])
            ext = ext.set_index("date")
            df = df.set_index("date")
            for col in ext.columns:
                if col in df.columns:
                    common_idx = df.index.intersection(ext.index)
                    if len(common_idx) > 0:
                        df.loc[common_idx, col] = pd.to_numeric(ext.loc[common_idx, col], errors="coerce")
            df = df.reset_index()

    # 외부 병합 후 생길 수 있는 개별 결측치만 0으로 처리
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(0.0)
    df["lev2x_etf_ret_pct"] = 2.0 * df["kospi_ret_pct"] - 0.015
    df["growth_minus_value_spread_pctp"] = df["ndx_ret_pct"] - df["value_ret_pct"]

    return df
