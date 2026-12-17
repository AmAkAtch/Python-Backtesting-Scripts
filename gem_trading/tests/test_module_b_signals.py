import pytest

from src.engine.alpha_scorer import (
    CryptoAssetFeatures,
    NseStockFeatures,
    score_crypto_candidates,
    score_nse_core_candidates,
    score_nse_tactical_candidates,
)
from src.engine.regime_radar import (
    CryptoRadarInputs,
    NseRadarInputs,
    RadarMemory,
    evaluate_crypto_radar,
    evaluate_nse_radar,
)


def test_mar_2020_cliff_defense_and_may_2020_breadth_thrust() -> None:
    # Mar 13, 2020: All 3 pillars red -> Cliff Defense skips 2-week hysteresis
    crash_snap, mem = evaluate_nse_radar(
        NseRadarInputs(
            week_end_date="2020-03-15",
            breadth_50=0.12,
            breadth_200=0.18,
            breadth_50_prev_week=0.30,
            breadth_50_15d_gain_pp=-25.0,
            nifty500_vs_sma200=0.84,
            india_vix=51.5,
            vix_252d_pct=0.99,
            flow_z_20d=-2.4,
            fii_20d_net_pos=False,
            dii_20d_net_pos=True,
            breadth_advancing=False,
        ),
        memory=RadarMemory(prev_state="CHOP"),
    )
    assert crash_snap.state == "STRESS"
    assert crash_snap.multiplier == 0.25
    assert "CLIFF_DEFENSE" in crash_snap.override_flags

    # May 2020: Breadth thrusts +28pp in 15 days while VIX still elevated -> immediate Expansion
    thrust_snap, _ = evaluate_nse_radar(
        NseRadarInputs(
            week_end_date="2020-05-24",
            breadth_50=0.45,
            breadth_200=0.28,
            breadth_50_prev_week=0.25,
            breadth_50_15d_gain_pp=28.0,
            nifty500_vs_sma200=0.91,
            india_vix=34.0,
            vix_252d_pct=0.92,
            flow_z_20d=0.15,
            fii_20d_net_pos=False,
            dii_20d_net_pos=True,
            breadth_advancing=True,
        ),
        memory=mem,
    )
    assert thrust_snap.state == "EXPANSION"
    assert thrust_snap.multiplier == 1.00
    assert "BREADTH_THRUST" in thrust_snap.override_flags


def test_jan_2025_low_vix_slow_bleed_triggers_stress_via_v21_cap() -> None:
    # Two weeks of broken breadth + FII distribution + calm VIX (~15)
    inp_w1 = NseRadarInputs(
        week_end_date="2025-01-26",
        breadth_50=0.22,
        breadth_200=0.31,
        breadth_50_prev_week=0.30,
        breadth_50_15d_gain_pp=-10.0,
        nifty500_vs_sma200=0.97,
        india_vix=15.4,
        vix_252d_pct=0.45,  # Calm VIX would normally score +1
        flow_z_20d=-1.45,
        fii_20d_net_pos=False,
        dii_20d_net_pos=True,
        breadth_advancing=False,
    )
    snap1, mem1 = evaluate_nse_radar(inp_w1, RadarMemory(prev_state="CHOP"))
    assert "VIX_BREADTH_CAP" in snap1.override_flags
    assert snap1.sub_scores["vix_eff"] == 0
    assert snap1.sub_scores["composite"] == -2
    assert snap1.state == "CHOP"  # 1st week held by hysteresis

    snap2, _ = evaluate_nse_radar(
        NseRadarInputs(**{**inp_w1.__dict__, "week_end_date": "2025-02-02"}),
        mem1,
    )
    assert snap2.state == "STRESS"
    assert snap2.multiplier == 0.25


def test_2022_crypto_winter_veto_and_bull_trap_block() -> None:
    # Jan 2022: BTC below SMA200 for 2 weeks while stablecoins STILL grow (+3.2%)
    veto_snap, mem = evaluate_crypto_radar(
        CryptoRadarInputs(
            week_end_date="2022-01-16",
            btc_close=42_500.0,
            btc_sma50=48_000.0,
            btc_sma200=48_500.0,
            btc_weeks_below_sma200=2,
            stablecoin_30d_pct=3.2,
            funding_7d_ann_pct=9.0,
            funding_7d_365d_pct=0.35,
        ),
        memory=RadarMemory(prev_state="CHOP"),
    )
    assert veto_snap.state == "STRESS"
    assert veto_snap.multiplier == 0.0
    assert "CRYPTO_MACRO_VETO" in veto_snap.override_flags

    # Late Mar 2022: 1-week relief bounce above SMA200 blocked by 2-week hysteresis
    trap_snap, _ = evaluate_crypto_radar(
        CryptoRadarInputs(
            week_end_date="2022-03-27",
            btc_close=46_800.0,
            btc_sma50=41_000.0,
            btc_sma200=46_200.0,
            btc_weeks_below_sma200=0,
            stablecoin_30d_pct=1.0,
            funding_7d_ann_pct=10.0,
            funding_7d_365d_pct=0.40,
        ),
        memory=mem,
    )
    assert trap_snap.state == "STRESS"


def test_alpha_scorer_guards_against_operator_chase_and_high_price() -> None:
    base = dict(
        sector="IT",
        sma50_inr=900.0,
        sma200_inr=800.0,
        atr10_inr=15.0,
        atr20_inr=20.0,
        atr50_inr=25.0,
        ret_12m_1m=0.35,
        ret_6m_1m=0.20,
        vol_126d_ann=0.25,
        median_turnover_20d_cr=50.0,
        circuit_days_63d=0,
        roe_ttm_pct=22.0,
        ocf_or_fin_eps_ok=True,
        prior_20d_high_inr=1000.0,
        week_high_inr=1030.0,
        week_low_inr=990.0,
        vol_ratio_20d=2.0,
        deliv_qty_ratio_20d=2.2,
        deliv_pct_above_median=True,
        rs_63d_vs_nifty500=0.12,
        sector_rs_63d_positive=True,
    )
    good = NseStockFeatures(isin="INE1", symbol="GOODCO", close_inr=1020.0, **base)
    too_expensive = NseStockFeatures(isin="INE2", symbol="TRENTLIKE", close_inr=6500.0, **base)
    operator_circ = NseStockFeatures(
        isin="INE3", symbol="CIRCCO", close_inr=1020.0, **{**base, "circuit_days_63d": 9, "vol_126d_ann": 0.08}
    )
    weak_dump = NseStockFeatures(
        isin="INE4", symbol="DUMPCO", close_inr=1005.0, **{**base, "week_high_inr": 1090.0, "week_low_inr": 1000.0}
    )

    core_tickets = score_nse_core_candidates(
        [good, too_expensive, operator_circ],
        quarantined_isins=set(),
        active_ticket_inr=5000.0,  # 60% cap = ₹3,000
    )
    assert [t.symbol for t in core_tickets] == ["GOODCO"]

    exp_radar, _ = evaluate_nse_radar(
        NseRadarInputs("2026-12-13", 0.65, 0.70, 0.60, 5.0, 1.08, 13.0, 0.30, 0.8, True, True, True),
        RadarMemory(prev_state="EXPANSION"),
    )
    tact_tickets = score_nse_tactical_candidates(
        [good, weak_dump], exp_radar, quarantined_isins=set(), active_ticket_inr=5000.0
    )
    assert [t.symbol for t in tact_tickets] == ["GOODCO"]

    # Crypto satellite must clear +0.50 VDA-adjusted hurdle
    crp_radar, _ = evaluate_crypto_radar(
        CryptoRadarInputs("2026-12-13", 95_000.0, 90_000.0, 75_000.0, 0, 2.5, 12.0, 0.40),
        RadarMemory(prev_state="EXPANSION"),
    )
    crp_tickets = score_crypto_candidates(
        [
            CryptoAssetFeatures("BTCUSDT", "BTC", 95_000.0, 82_000.0, 3_000.0, 2e9, 0.25, 0.45),
            CryptoAssetFeatures("ETHUSDT", "ETH", 3_500.0, 3_100.0, 140.0, 9e8, 0.30, 0.60),  # q = 0.08 < 0.50
            CryptoAssetFeatures("SOLUSDT", "SOL", 220.0, 175.0, 12.0, 6e8, 0.70, 0.70),      # q = 0.64 >= 0.50
        ],
        crp_radar=crp_radar,
        usdinr=85.0,
    )
    assert [t.symbol for t in crp_tickets] == ["BTC", "SOL"]