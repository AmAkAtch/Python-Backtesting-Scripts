import pytest

from src.accounting.tax_ledger import SQLiteTaxLedger, get_indian_fy
from src.contracts import FillEvent


def test_indian_fy_boundary() -> None:
    assert get_indian_fy("2026-03-31") == "FY2025-26"
    assert get_indian_fy("2026-04-01") == "FY2026-27"


def test_fifo_ltcg_365_day_cliff_and_exemption(tmp_path) -> None:
    ledger = SQLiteTaxLedger(tmp_path / "desk.db")

    # Lot 1: 365 days held -> LTCG; Lot 2: 364 days held -> STCG
    ledger.record_fill(
        FillEvent(
            event_id="buy_1",
            fill_date="2025-05-01",
            sleeve="nse_core",
            asset_class="NSE_EQ",
            isin_or_pair="INE001A01036",
            symbol="TESTCORP",
            side="BUY",
            qty=10,
            price_inr=1000.0,
            direct_charges_inr=0.0,
        )
    )
    ledger.record_fill(
        FillEvent(
            event_id="buy_2",
            fill_date="2025-05-02",
            sleeve="nse_core",
            asset_class="NSE_EQ",
            isin_or_pair="INE001A01036",
            symbol="TESTCORP",
            side="BUY",
            qty=10,
            price_inr=1000.0,
            direct_charges_inr=0.0,
        )
    )

    # Sell 15 shares on 2026-05-01 @ ₹1,200 (10 shares @ 365d LTCG, 5 shares @ 364d STCG)
    ledger.record_fill(
        FillEvent(
            event_id="sell_1",
            fill_date="2026-05-01",
            sleeve="nse_core",
            asset_class="NSE_EQ",
            isin_or_pair="INE001A01036",
            symbol="TESTCORP",
            side="SELL",
            qty=15,
            price_inr=1200.0,
            direct_charges_inr=21.24,
        )
    )

    fy = ledger.get_fy_tax_summary("FY2026-27")
    # LTCG gain = 10*200 - (21.24 * 10/15) = 1985.84 -> under ₹1.25L exemption => ₹0 tax
    # STCG gain = 5*200 - (21.24 * 5/15) = 992.92 -> taxed @ 20% => ₹198.584
    assert fy["nse_ltcg_net_inr"] == pytest.approx(1985.84, rel=1e-4)
    assert fy["nse_stcg_net_inr"] == pytest.approx(992.92, rel=1e-4)
    assert fy["total_est_tax_inr"] == pytest.approx(992.92 * 0.20, rel=1e-4)
    ledger.close()


def test_crypto_vda_zero_cross_trade_loss_offset_and_tds(tmp_path) -> None:
    ledger = SQLiteTaxLedger(tmp_path / "desk.db")

    # Trade A: BTC gain of +₹4,000
    ledger.record_fill(
        FillEvent(
            event_id="btc_buy",
            fill_date="2026-06-01",
            sleeve="crypto_core",
            asset_class="CRYPTO_VDA",
            isin_or_pair="BTCUSDT",
            symbol="BTC",
            side="BUY",
            qty=0.1,
            price_inr=60_000.0,
            direct_charges_inr=0.0,
        )
    )
    ledger.record_fill(
        FillEvent(
            event_id="btc_sell",
            fill_date="2026-07-01",
            sleeve="crypto_core",
            asset_class="CRYPTO_VDA",
            isin_or_pair="BTCUSDT",
            symbol="BTC",
            side="SELL",
            qty=0.1,
            price_inr=100_000.0,
            direct_charges_inr=0.0,
            tds_deducted_inr=100.0,
        )
    )

    # Trade B: ETH loss of -₹3,000 in same FY (must NOT offset BTC's +₹4,000 gain)
    ledger.record_fill(
        FillEvent(
            event_id="eth_buy",
            fill_date="2026-06-01",
            sleeve="crypto_core",
            asset_class="CRYPTO_VDA",
            isin_or_pair="ETHUSDT",
            symbol="ETH",
            side="BUY",
            qty=1.0,
            price_inr=10_000.0,
            direct_charges_inr=0.0,
        )
    )
    ledger.record_fill(
        FillEvent(
            event_id="eth_sell",
            fill_date="2026-07-15",
            sleeve="crypto_core",
            asset_class="CRYPTO_VDA",
            isin_or_pair="ETHUSDT",
            symbol="ETH",
            side="SELL",
            qty=1.0,
            price_inr=7_000.0,
            direct_charges_inr=0.0,
            tds_deducted_inr=70.0,
        )
    )

    fy = ledger.get_fy_tax_summary("FY2026-27")
    assert fy["vda_taxable_gains_inr"] == pytest.approx(4000.0)
    assert fy["vda_unusable_loss_inr"] == pytest.approx(3000.0)
    assert fy["total_est_tax_inr"] == pytest.approx(1200.0)  # 30% of ₹4,000, NOT ₹1,000
    assert fy["vda_tds_credit_inr"] == pytest.approx(170.0)
    ledger.close()


def test_conservation_invariant_and_idempotency(tmp_path) -> None:
    ledger = SQLiteTaxLedger(tmp_path / "desk.db")
    ledger.record_cash_movement("inflow_m1", "2026-05-01", "EXTERNAL_INFLOW", 5000.0)
    ledger.record_cash_movement("dust_m1", "2026-05-01", "CASH_DUST", 1400.0)

    buy = FillEvent(
        event_id="buy_m1",
        fill_date="2026-05-01",
        sleeve="nse_core",
        asset_class="NSE_EQ",
        isin_or_pair="INE002A01018",
        symbol="RELIANCE",
        side="BUY",
        qty=2,
        price_inr=1800.0,
        direct_charges_inr=0.0,
    )
    ledger.record_fill(buy)
    ledger.record_fill(buy)  # Duplicate replay must be a safe no-op

    assert ledger.verify_conservation_invariant() is True
    ledger.close()