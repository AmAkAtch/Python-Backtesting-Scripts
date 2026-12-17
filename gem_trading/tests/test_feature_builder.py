from datetime import date, timedelta

import polars as pl
import pytest

from src.backtest.simulator import BacktestSimulator
from src.engine.feature_builder import build_weekly_market_frames


def test_feature_builder_split_scaling_winsorization_and_pit_fundamentals(tmp_path) -> None:
    silver = tmp_path / "silver"
    (silver / "nse_eod_daily").mkdir(parents=True)

    # Generate 280 trading days (~13 months) so 252d momentum & 200d SMAs populate
    start = date(2025, 1, 1)
    days = [start + timedelta(days=i) for i in range(400) if (start + timedelta(days=i)).weekday() < 5][:280]

    eod_rows = []
    macro_rows = []
    for idx, d in enumerate(days):
        # Simulate a 1:2 split on day 200: nominal price halves, adj_factor jumps 0.5 -> 1.0
        post_split = idx >= 200
        adj_factor = 1.0 if post_split else 0.5
        adj_px = 500.0 * (1.0 + 0.0015 * idx)
        nom_px = adj_px / adj_factor

        # Inject a single ₹50,000 Cr block-deal outlier on day 250 to verify winsorization
        fii_flow = 50_000.0 if idx == 250 else 500.0

        eod_rows.append(
            {
                "trade_date": d.isoformat(),
                "isin": "INE001A01036",
                "symbol": "SPLITCO",
                "series": "EQ",
                "open": nom_px * 0.995,
                "high": nom_px * 1.01,
                "low": nom_px * 0.99,
                "close": nom_px,
                "adj_factor": adj_factor,
                "adj_close": adj_px,
                "volume": 500_000.0 if idx < 275 else 1_200_000.0,
                "turnover_inr": 25e7,
                "deliv_qty": 250_000.0 if idx < 275 else 650_000.0,
                "deliv_pct": 50.0 if idx < 275 else 54.0,
                "hit_circuit_flag": False,
            }
        )
        macro_rows.append(
            {
                "trade_date": d.isoformat(),
                "nifty500_close": 20_000.0 * (1.0 + 0.0005 * idx),
                "india_vix": 14.0,
                "usdinr": 85.0,
                "fii_net_cr": fii_flow,
                "dii_net_cr": 400.0,
                "nse_total_turnover_cr": 100_000.0,
                "liquidcase_close": 1000.0,
            }
        )

    pl.DataFrame(eod_rows).write_parquet(silver / "nse_eod_daily" / "year=2025.parquet")
    pl.DataFrame(macro_rows).write_parquet(silver / "nse_macro_daily.parquet")

    # PIT Fundamental: Q3 ends 2025-12-31, filed 45 days later (2026-02-14)
    # Earlier filing has ROE=18%, later filing has ROE=28%
    pl.DataFrame(
        [
            {"isin": "INE001A01036", "symbol": "SPLITCO", "quarter_end": "2025-09-30", "filing_date": "2025-11-10", "roe_ttm": 18.0, "ocf_ttm_cr": 100.0, "eps_yoy_pct": 15.0, "sector_index": "NIFTY_IT"},
            {"isin": "INE001A01036", "symbol": "SPLITCO", "quarter_end": "2025-12-31", "filing_date": "2026-02-14", "roe_ttm": 28.0, "ocf_ttm_cr": 120.0, "eps_yoy_pct": 22.0, "sector_index": "NIFTY_IT"},
        ]
    ).write_parquet(silver / "nse_fundamentals_pit.parquet")

    # Crypto daily series covering same span
    crp_rows = []
    for i in range(420):
        cd = start + timedelta(days=i)
        btc = 70_000.0 * (1.0 + 0.0008 * i)
        crp_rows.append(
            {
                "utc_date": cd.isoformat(),
                "symbol": "BTCUSDT",
                "open_usd": btc * 0.99,
                "high_usd": btc * 1.02,
                "low_usd": btc * 0.98,
                "close_usd": btc,
                "volume_usd": 2e9,
                "funding_rate_daily_avg": 0.0001,
                "total_stablecoin_mcap_usd": 180e9 * (1.0 + 0.0007 * i),
            }
        )
    pl.DataFrame(crp_rows).write_parquet(silver / "crypto_daily.parquet")

    # Pick two Sundays before the 2026-02-14 filing date
    sundays = [d.isoformat() for d in (date(2026, 1, 4), date(2026, 1, 11), date(2026, 1, 18))]
    frames = build_weekly_market_frames(silver, week_end_dates=sundays, base_monthly_inflow_inr=5000.0)

    assert len(frames) == 3
    f0 = frames[0]
    assert f0.is_payday is True
    assert f0.nse_radar_in.breadth_200 == pytest.approx(1.0)
    # Winsorization prevents the single ₹50,000 Cr block deal from producing an absurd z-score
    assert abs(f0.nse_radar_in.flow_z_20d) < 5.0

    # Verify PIT fundamental guard: must see ROE=18%, NOT the future 28% filed on 2026-02-14
    stk = f0.nse_stocks[0]
    assert stk.roe_ttm_pct == pytest.approx(18.0)
    # Verify split continuity: positive 12m-1m momentum (no artificial -50% split crash!)
    assert stk.ret_12m_1m > 0.25

    # Verify seamless execution inside Module E BacktestSimulator
    sim = BacktestSimulator(tmp_path / "bt.db")
    rep = sim.run(frames)
    assert rep.conservation_ok is True
    sim.ledger.close()