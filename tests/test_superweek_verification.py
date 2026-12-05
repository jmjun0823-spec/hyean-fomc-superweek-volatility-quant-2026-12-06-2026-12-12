# tests/test_superweek_verification.py
from pathlib import Path
import numpy as np
import pandas as pd
from src.pipeline_workflow import run_pipeline


def test_full_superweek_verification_pipeline(tmp_path: Path) -> None:
    run_pipeline(Path("config/universe_config.yaml"), tmp_path)

    # 1. 전수 검증 판정 CSV 확인
    audit_csv = tmp_path / "all_14_claims_verification.csv"
    assert audit_csv.exists(), "전수 검증 판정 CSV가 생성되지 않았습니다."
    audit_df = pd.read_csv(audit_csv)
    assert len(audit_df) == 14
    assert (audit_df["status"] == "VERIFIED").all(), f"미검증 항목 존재: {audit_df[audit_df['status'] != 'VERIFIED']}"

    # 2. 2,000경로 몬테카를로 CSV(mc_superweek_paths.csv) 스키마 및 정합성 검증
    mc_csv = tmp_path / "mc_superweek_paths.csv"
    assert mc_csv.exists(), "mc_superweek_paths.csv가 생성되지 않았습니다."
    mc_df = pd.read_csv(mc_csv)
    assert mc_df.shape == (2000, 9), f"예상 shape (2000, 9) 불일치: {mc_df.shape}"
    expected_cols = [
        "path_id",
        "us10y_rate",
        "fed_hike_bp",
        "twin_shock_spread",
        "daily_swing_vol",
        "avgo_ai_surprise",
        "hyean_roadmap_ret_pct",
        "unhedged_2x_ret_pct",
        "roadmap_outperf_pctp",
    ]
    assert mc_df.columns.tolist() == expected_cols
    assert np.allclose(
        mc_df["roadmap_outperf_pctp"],
        mc_df["hyean_roadmap_ret_pct"] - mc_df["unhedged_2x_ret_pct"],
        atol=1e-4,
    )

    # 3. 4종 고해상도 PNG 차트 생성 확인
    expected_charts = [
        "chart_1_macro_ai_decoupling_2010_2026.png",
        "chart_2_twin_shock_and_krx_events.png",
        "chart_3_volatility_drag_verification.png",
        "chart_4_portfolio_sharpe_roadmap.png",
    ]
    for chart in expected_charts:
        assert (tmp_path / chart).exists(), f"차트 누락: {chart}"
