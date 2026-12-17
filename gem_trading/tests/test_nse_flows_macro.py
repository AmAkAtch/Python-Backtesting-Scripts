import json

import polars as pl
import pytest

from src.ingest.nse_flows_macro import (
    build_nse_macro_daily,
    build_split_adj_factor_series,
    parse_nse_fii_dii_json,
    reapply_split_factors_to_silver_eod,
)


def test_parse_nse_fii_dii_json_handles_commas_and_labels() -> None:
    payload = json.dumps(
        [
            {"category": "FII/FPI *", "date": "11-Dec-2026", "buyValue": "14,200.50", "sellValue": "15,500.25", "netValue": "-1,299.75"},
            {"category": "DII **", "date": "11-Dec-2026", "buyValue": "16,100.00", "sellValue": "13,900.00", "netValue": "2,200.00"},
        ]
    ).encode("utf-8")

    df = parse_nse_fii_dii_json(payload)
    assert df.height == 1
    row = df.to_dicts()[0]
    assert row["trade_date"] == "2026-12-11"
    assert row["fii_net_cr"] == pytest.approx(-1299.75)
    assert row["dii_net_cr"] == pytest.approx(2200.0)


def test_reverse_cumulative_split_factors_and_eod_reapply(tmp_path) -> None:
    dates = ["2024-01-10", "2024-06-15", "2025-02-01"]
    # 2:1 split on 2024-05-01 and 5:1 split on 2025-01-01
    factors = build_split_adj_factor_series(dates, {"2024-05-01": 2.0, "2025-01-01": 5.0})
    assert factors["2024-01-10"] == pytest.approx(0.10)  # 1 / (2 * 5)
    assert factors["2024-06-15"] == pytest.approx(0.20)  # 1 / 5
    assert factors["2025-02-01"] == pytest.approx(1.00)

    silver = tmp_path / "silver"
    eod_dir = silver / "nse_eod_daily"
    eod_dir.mkdir(parents=True)
    pl.DataFrame(
        [
            {"trade_date": "2024-01-10", "isin": "INE1", "close": 1000.0, "adj_factor": 1.0, "adj_close": 1000.0, "turnover_inr": 50e7},
            {"trade_date": "2025-02-01", "isin": "INE1", "close": 100.0, "adj_factor": 1.0, "adj_close": 100.0, "turnover_inr": 60e7},
        ]
    ).write_parquet(eod_dir / "year=2024.parquet")

    patched_cnt = reapply_split_factors_to_silver_eod(
        silver, splits_by_isin={"INE1": {"2024-05-01": 2.0, "2025-01-01": 5.0}}
    )
    assert patched_cnt == 1
    out = pl.read_parquet(eod_dir / "year=2024.parquet").sort("trade_date")
    assert out["adj_close"][0] == pytest.approx(100.0)
    assert out["adj_close"][1] == pytest.approx(100.0)


def test_build_nse_macro_daily_schema_and_turnover_join(tmp_path) -> None:
    macro_yf = pl.DataFrame(
        {
            "trade_date": ["2026-12-10", "2026-12-11"],
            "nifty500_close": [22000.0, 22150.0],
            "india_vix": [13.5, 13.8],
            "usdinr": [85.0, 85.1],
            "liquidcase_close": [105.2, 105.22],
        }
    )
    fii_dii = pl.DataFrame(
        {"trade_date": ["2026-12-11"], "fii_net_cr": [-1299.75], "dii_net_cr": [2200.0]}
    )
    turnover = pl.DataFrame({"trade_date": ["2026-12-11"], "nse_total_turnover_cr": [112_500.0]})

    out_path = tmp_path / "nse_macro_daily.parquet"
    df = build_nse_macro_daily(macro_yf, fii_dii, turnover, output_path=out_path)

    assert out_path.exists()
    assert df.columns == [
        "trade_date",
        "nifty500_close",
        "india_vix",
        "usdinr",
        "fii_net_cr",
        "dii_net_cr",
        "nse_total_turnover_cr",
        "liquidcase_close",
    ]
    assert df["nse_total_turnover_cr"][1] == pytest.approx(112_500.0)
    assert df["fii_net_cr"][0] == pytest.approx(0.0)