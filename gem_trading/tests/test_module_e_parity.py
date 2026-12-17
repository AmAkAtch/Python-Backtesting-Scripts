from datetime import date, timedelta

from src.backtest.simulator import BacktestSimulator, DeskOrchestrator, StrategyConfig, WeeklyMarketFrame
from src.backtest.walk_forward import run_parameter_sensitivity_suite
from src.desk.sunday_scan import render_sunday_action_ticket
from src.engine.alpha_scorer import CryptoAssetFeatures, NseStockFeatures
from src.engine.inflow_router import TrancheMachineState
from src.engine.regime_radar import CryptoRadarInputs, NseRadarInputs, RadarMemory


def _synthetic_frames(n_weeks: int = 24) -> list[WeeklyMarketFrame]:
    """24-week synthetic cycle including a Monday +15% gap-up test on Week 0."""
    frames: list[WeeklyMarketFrame] = []
    start = date(2026, 1, 4)

    for w in range(n_weeks):
        wk_dt = start + timedelta(days=7 * w)
        mon_dt = wk_dt + timedelta(days=1)
        is_payday = (w % 4 == 0)

        # Steady uptrend with mid-cycle dip on weeks 10-13
        mult = 1.0 + 0.015 * w if w < 10 else (0.95 - 0.01 * (w - 10) if w < 14 else 1.02 + 0.02 * (w - 14))
        px_a = round(1000.0 * mult, 2)
        px_b = round(1200.0 * (mult + 0.01), 2)
        btc_usd = round(80_000.0 * mult, 2)
        usdinr = 85.0

        # Force Stock A to gap up +15% on Week 0 Monday to prove hard limit guard skips it
        mon_px_a = round(px_a * 1.15, 2) if w == 0 else px_a

        stocks = [
            NseStockFeatures(
                isin="INE_A", symbol="ALPHA", sector="IT", close_inr=px_a,
                sma50_inr=px_a * 0.94, sma200_inr=px_a * 0.85, atr10_inr=12.0, atr20_inr=18.0, atr50_inr=22.0,
                ret_12m_1m=0.40, ret_6m_1m=0.22, vol_126d_ann=0.24, median_turnover_20d_cr=50.0,
                circuit_days_63d=0, roe_ttm_pct=22.0, ocf_or_fin_eps_ok=True,
                prior_20d_high_inr=px_a * 0.99, week_high_inr=px_a * 1.01, week_low_inr=px_a * 0.97,
                vol_ratio_20d=1.9, deliv_qty_ratio_20d=2.1, deliv_pct_above_median=True,
                rs_63d_vs_nifty500=0.14, sector_rs_63d_positive=True,
            ),
            NseStockFeatures(
                isin="INE_B", symbol="BETA", sector="PHARMA", close_inr=px_b,
                sma50_inr=px_b * 0.95, sma200_inr=px_b * 0.86, atr10_inr=14.0, atr20_inr=20.0, atr50_inr=25.0,
                ret_12m_1m=0.32, ret_6m_1m=0.18, vol_126d_ann=0.23, median_turnover_20d_cr=45.0,
                circuit_days_63d=0, roe_ttm_pct=20.0, ocf_or_fin_eps_ok=True,
                prior_20d_high_inr=px_b * 0.995, week_high_inr=px_b * 1.01, week_low_inr=px_b * 0.98,
                vol_ratio_20d=1.8, deliv_qty_ratio_20d=2.0, deliv_pct_above_median=True,
                rs_63d_vs_nifty500=0.10, sector_rs_63d_positive=True,
            ),
        ]
        crp = [
            CryptoAssetFeatures("BTCUSDT", "BTC", btc_usd, btc_usd * 0.88, 2500.0, 2e9, 0.25, 0.45),
        ]

        frames.append(
            WeeklyMarketFrame(
                week_end_date=wk_dt.isoformat(),
                is_payday=is_payday,
                inflow_inr=5000.0 if is_payday else 0.0,
                nse_radar_in=NseRadarInputs(wk_dt.isoformat(), 0.65, 0.70, 0.62, 5.0, 1.05, 13.5, 0.35, 0.7, True, True, True),
                crp_radar_in=CryptoRadarInputs(wk_dt.isoformat(), btc_usd, btc_usd * 0.95, btc_usd * 0.85, 0, 2.0, 10.0, 0.40),
                nse_stocks=stocks,
                crypto_assets=crp,
                usdinr=usdinr,
                nifty500_close=20_000.0 * mult,
                nifty500_week_low=19_600.0 * mult,
                nifty500_week_high=20_200.0 * mult,
                btc_week_low_usd=btc_usd * 0.96,
                btc_week_high_usd=btc_usd * 1.03,
                sunday_prices_inr={"INE_A": px_a, "INE_B": px_b, "BTCUSDT": btc_usd * usdinr},
                intraperiod_lows_inr={"INE_A": px_a * 0.98, "INE_B": px_b * 0.98, "BTCUSDT": btc_usd * usdinr * 0.97},
                monday_open_inr={"INE_A": mon_px_a, "INE_B": px_b, "BTCUSDT": btc_usd * usdinr},
                monday_date=mon_dt.isoformat(),
            )
        )
    return frames


def test_backtest_gap_skip_conservation_and_sunday_ticket_parity(tmp_path) -> None:
    frames = _synthetic_frames(24)
    sim = BacktestSimulator(tmp_path / "bt.db", cfg=StrategyConfig())
    rep = sim.run(frames)

    assert rep.conservation_ok is True
    assert rep.skipped_gap_orders >= 1  # Week 0 +15% Monday gap-up on ALPHA blocked cleanly
    assert rep.total_contributed_inr == 30_000.0

    # Verify Sunday CLI renders cleanly from the exact same DeskOrchestrator
    ev = DeskOrchestrator().evaluate_week(
        frames[0], sim.ledger, RadarMemory("EXPANSION"), RadarMemory("EXPANSION"),
        TrancheMachineState("NSE"), TrancheMachineState("CRYPTO"),
    )
    ticket_md = render_sunday_action_ticket(ev, sim.ledger)
    assert "SUNDAY ACTION TICKET" in ticket_md
    assert "MAX LIMIT" in ticket_md
    sim.ledger.close()


def test_parameter_sensitivity_suite_executes_all_shocks() -> None:
    frames = _synthetic_frames(16)
    results = run_parameter_sensitivity_suite(frames)
    assert len(results) == 11
    assert all(r.report.conservation_ok for r in results)