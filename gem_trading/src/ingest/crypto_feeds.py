from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from src.ingest.http_client import HttpFetcher, fetch_or_load_raw

BINANCE_KLINES_URL = "https://data-api.binance.vision/api/v3/klines?symbol={symbol}&interval=1d&limit={limit}"
BINANCE_FUNDING_URL = "https://fapi.binance.com/fapi/v1/fundingRate?symbol={symbol}&limit={limit}"
DEFILLAMA_STABLE_URL = "https://stablecoins.llama.fi/stablecoincharts/all"


def parse_binance_klines(raw_json_bytes: bytes, symbol: str) -> pl.DataFrame:
    rows = json.loads(raw_json_bytes.decode("utf-8"))
    records = []
    for k in rows:
        utc_date = datetime.fromtimestamp(k[0] / 1000.0, tz=timezone.utc).date().isoformat()
        records.append(
            {
                "utc_date": utc_date,
                "symbol": symbol,
                "open_usd": float(k[1]),
                "high_usd": float(k[2]),
                "low_usd": float(k[3]),
                "close_usd": float(k[4]),
                "volume_usd": float(k[7]),  # quote asset volume in USDT
            }
        )
    return pl.DataFrame(records).sort("utc_date")


def parse_binance_funding_daily(raw_json_bytes: bytes, symbol: str) -> pl.DataFrame:
    """Aggregate 8-hour perpetual funding rates into daily mean & annualized %."""
    rows = json.loads(raw_json_bytes.decode("utf-8"))
    if not rows:
        return pl.DataFrame(
            schema={"utc_date": pl.Utf8, "symbol": pl.Utf8, "funding_rate_daily_avg": pl.Float64, "funding_ann_pct": pl.Float64}
        )
    records = [
        {
            "utc_date": datetime.fromtimestamp(r["fundingTime"] / 1000.0, tz=timezone.utc).date().isoformat(),
            "symbol": symbol,
            "rate": float(r["fundingRate"]),
        }
        for r in rows
    ]
    return (
        pl.DataFrame(records)
        .group_by(["utc_date", "symbol"])
        .agg(pl.col("rate").mean().alias("funding_rate_daily_avg"))
        .with_columns((pl.col("funding_rate_daily_avg") * 3.0 * 365.0 * 100.0).alias("funding_ann_pct"))
        .sort("utc_date")
    )


def parse_defillama_stablecoins(raw_json_bytes: bytes) -> pl.DataFrame:
    """Extract global daily USD stablecoin circulating market cap + 30-day % change."""
    rows = json.loads(raw_json_bytes.decode("utf-8"))
    records = []
    for r in rows:
        ts = int(r["date"])
        mcap = float(r.get("totalCirculatingUSD", {}).get("peggedUSD", 0.0))
        if mcap > 0:
            records.append(
                {
                    "utc_date": datetime.fromtimestamp(ts, tz=timezone.utc).date().isoformat(),
                    "total_stablecoin_mcap_usd": mcap,
                }
            )
    return (
        pl.DataFrame(records)
        .unique(subset=["utc_date"], keep="last")
        .sort("utc_date")
        .with_columns(
            (
                (pl.col("total_stablecoin_mcap_usd") / pl.col("total_stablecoin_mcap_usd").shift(30) - 1.0)
                * 100.0
            ).alias("stablecoin_30d_pct")
        )
    )


def fetch_crypto_bundle(
    fetcher: HttpFetcher,
    raw_dir: Path,
    as_of_date: str,
    symbols: list[str],
    limit_days: int = 400,
) -> pl.DataFrame:
    stable_bytes = fetch_or_load_raw(
        fetcher,
        DEFILLAMA_STABLE_URL,
        raw_dir / "crypto" / f"stablecoins_{as_of_date}.json",
    )
    stable_df = parse_defillama_stablecoins(stable_bytes)

    frames: list[pl.DataFrame] = []
    for sym in symbols:
        k_bytes = fetch_or_load_raw(
            fetcher,
            BINANCE_KLINES_URL.format(symbol=sym, limit=limit_days),
            raw_dir / "crypto" / f"klines_{sym}_{as_of_date}.json",
        )
        f_bytes = fetch_or_load_raw(
            fetcher,
            BINANCE_FUNDING_URL.format(symbol=sym, limit=min(1000, limit_days * 3)),
            raw_dir / "crypto" / f"funding_{sym}_{as_of_date}.json",
        )
        k_df = parse_binance_klines(k_bytes, sym)
        f_df = parse_binance_funding_daily(f_bytes, sym)
        merged = (
            k_df.join(f_df, on=["utc_date", "symbol"], how="left")
            .join(stable_df, on="utc_date", how="left")
            .filter(pl.col("utc_date") <= as_of_date)
        )
        frames.append(merged)

    return pl.concat(frames, how="vertical_relaxed").sort(["symbol", "utc_date"])