from src.accounting.tax_ledger import SQLiteTaxLedger
from src.cli import main


def test_cli_log_fill_buy_dust_and_sell_tax_rollup(tmp_path) -> None:
    db = tmp_path / "desk.db"

    # 1. Monday BUY with ₹5,000 budget -> 3 shares @ ₹1,350 (₹4,050) + ₹14.18 charges => ₹935.82 CASH_DUST
    rc_buy = main(
        [
            "--db", str(db),
            "log-fill",
            "--date", "2026-05-04",
            "--sleeve", "nse_core",
            "--asset-class", "NSE_EQ",
            "--isin-or-pair", "INE002A01018",
            "--symbol", "RELIANCE",
            "--side", "BUY",
            "--qty", "3",
            "--price", "1350.0",
            "--charges", "14.18",
            "--budget", "5000.0",
            "--inflow", "5000.0",
            "--stop", "1080.0",
        ]
    )
    assert rc_buy == 0

    # 2. Partial SELL of 2 shares @ ₹1,500 -> credits RAIL_LIQUIDCASE & logs FY2026-27 STCG
    rc_sell = main(
        [
            "--db", str(db),
            "log-fill",
            "--date", "2026-09-10",
            "--sleeve", "nse_core",
            "--asset-class", "NSE_EQ",
            "--isin-or-pair", "INE002A01018",
            "--symbol", "RELIANCE",
            "--side", "SELL",
            "--qty", "2",
            "--price", "1500.0",
            "--charges", "31.74",
        ]
    )
    assert rc_sell == 0

    ledger = SQLiteTaxLedger(db)
    assert abs(ledger.get_bucket_balance("CASH_DUST") - 935.82) < 0.01
    assert abs(ledger.get_bucket_balance("RAIL_LIQUIDCASE") - 2968.26) < 0.01
    assert ledger.verify_conservation_invariant() is True
    fy = ledger.get_fy_tax_summary("FY2026-27")
    assert fy["nse_stcg_net_inr"] > 0
    ledger.close()