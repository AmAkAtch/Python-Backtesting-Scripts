import io
import json
import zipfile
from datetime import date, datetime, timezone

import pytest

from src.ingest.crypto_feeds import parse_binance_funding_daily, parse_defillama_stablecoins
from src.ingest.nse_bhavcopy import parse_sec_bhavdata_with_isin


def _make_udiff_zip(csv_text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("BhavCopy_NSE_CM.csv", csv_text)
    return buf.getvalue()


def test_nse_holiday_date1_guard_blocks_stale_file() -> None:
    stale_sec = (
        "SYMBOL, SERIES, DATE1, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, CLOSE_PRICE, "
        "TTL_TRD_QNTY, TURNOVER_LACS, DELIV_QTY, DELIV_PER\n"
        "RELIANCE, EQ, 11-Dec-2026, 1300, 1310, 1295, 1305, 100000, 13050, 50000, 50.0\n"
    ).encode("utf-8")
    udiff = _make_udiff_zip("TckrSymb,SctySrs,ISIN\nRELIANCE,EQ,INE002A01018\n")

    with pytest.raises(ValueError, match="holiday/stale file guard"):
        parse_sec_bhavdata_with_isin(stale_sec, udiff, expected_date=date(2026, 12, 12))


def test_nse_isin_join_quarantine_and_circuit_flag() -> None:
    sec = (
        "SYMBOL, SERIES, DATE1, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, CLOSE_PRICE, "
        "TTL_TRD_QNTY, TURNOVER_LACS, DELIV_QTY, DELIV_PER\n"
        "LTIM, EQ, 11-Dec-2026, 6000, 6100, 5950, 6050, 200000, 121000, 120000, 60.0\n"
        "CIRCUITCO, EQ, 11-Dec-2026, 100, 100, 100, 100, 5000, 5, 5000, 100.0\n"
        "BADROW, EQ, 11-Dec-2026, 500, 480, 490, 500, 1000, 5, -, -\n"
    ).encode("utf-8")
    udiff = _make_udiff_zip(
        "TckrSymb,SctySrs,ISIN\n"
        "LTIM,EQ,INE214T01019\n"
        "CIRCUITCO,EQ,INE999X01011\n"
        "BADROW,EQ,INE000B01010\n"
    )

    df, quarantined = parse_sec_bhavdata_with_isin(
        sec, udiff, expected_date=date(2026, 12, 11), adj_factors={"INE214T01019": 0.5}
    )

    assert quarantined == ["INE000B01010"]
    assert df.height == 2

    ltim = df.filter(df["symbol"] == "LTIM").to_dicts()[0]
    assert ltim["isin"] == "INE214T01019"
    assert ltim["adj_close"] == pytest.approx(3025.0)
    assert ltim["hit_circuit_flag"] is False

    circ = df.filter(df["symbol"] == "CIRCUITCO").to_dicts()[0]
    assert circ["hit_circuit_flag"] is True


def test_crypto_funding_annualization_and_stablecoin_30d_delta() -> None:
    ts_ms = int(datetime(2026, 12, 11, 8, 0, tzinfo=timezone.utc).timestamp() * 1000)
    funding_bytes = json.dumps(
        [
            {"fundingTime": ts_ms, "fundingRate": "0.0001"},
            {"fundingTime": ts_ms + 28_800_000, "fundingRate": "0.0003"},
        ]
    ).encode("utf-8")

    fdf = parse_binance_funding_daily(funding_bytes, "BTCUSDT")
    # Mean daily 8h rate = 0.0002 => annualized = 0.0002 * 3 * 365 * 100 = 21.9%
    assert fdf["funding_ann_pct"][0] == pytest.approx(21.9, rel=1e-4)

    base_ts = int(datetime(2026, 11, 1, 0, 0, tzinfo=timezone.utc).timestamp())
    stable_payload = [
        {"date": str(base_ts + i * 86400), "totalCirculatingUSD": {"peggedUSD": 100e9 if i < 30 else 102e9}}
        for i in range(31)
    ]
    sdf = parse_defillama_stablecoins(json.dumps(stable_payload).encode("utf-8"))
    assert sdf["stablecoin_30d_pct"][-1] == pytest.approx(2.0, rel=1e-4)