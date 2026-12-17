from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Iterable

import polars as pl

from src.ingest.http_client import HttpFetcher, fetch_or_load_raw
from src.ingest.warehouse import atomic_write_parquet

NSE_FII_DII_URL = "https://www.nseindia.com/api/fiidiiTradeReact"

MACRO_TICKERS: dict[str, str] = {
    "nifty500_close": "^CRSLDX",
    "india_vix": "^INDIAVIX",
    "usdinr": "USDINR=X",
    "liquidcase_close": "LIQUIDCASE.NS",
    "liquidbees_close": "LIQUIDBEES.NS",
}


def _parse_float_str(raw: str | float | int | None) -> float:
    if raw is None:
        return 0.0
    if isinstance(raw, (int, float)):
        return float(raw)
    cleaned = raw.replace(",", "").strip()
    return float(cleaned) if cleaned and cleaned != "-" else 0.0


def _parse_any_date(raw: str) -> str:
    cleaned = raw.strip()
    for fmt in ("%d-%b-%Y", "%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(cleaned, fmt).date().isoformat()
        except ValueError:
            continue
    raise ValueError(f"Unrecognized date format in FII/DII feed: {raw!r}")


def parse_nse_fii_dii_json(raw_json_bytes: bytes) -> pl.DataFrame:
    """
    Parse NSE /api/fiidiiTradeReact JSON into a single daily row:
    columns = [trade_date, fii_net_cr, dii_net_cr].
    """
    rows = json.loads(raw_json_bytes.decode("utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Empty or malformed NSE FII/DII payload")

    by_date: dict[str, dict[str, float]] = {}
    for item in rows:
        cat = str(item.get("category", "")).upper()
        dt_iso = _parse_any_date(str(item["date"]))
        net_val = _parse_float_str(item.get("netValue"))
        bucket = by_date.setdefault(dt_iso, {"fii_net_cr": 0.0, "dii_net_cr": 0.0})

        if "FII" in cat or "FPI" in cat:
            bucket["fii_net_cr"] += net_val
        elif "DII" in cat:
            bucket["dii_net_cr"] += net_val

    records = [
        {"trade_date": dt, "fii_net_cr": vals["fii_net_cr"], "dii_net_cr": vals["dii_net_cr"]}
        for dt, vals in sorted(by_date.items())
    ]
    return pl.DataFrame(
        records,
        schema={"trade_date": pl.Utf8, "fii_net_cr": pl.Float64, "dii_net_cr": pl.Float64},
    )


def upsert_fii_dii_history(
    new_rows: pl.DataFrame,
    store_path: Path,
) -> pl.DataFrame:
    """Append or overwrite dates inside data/silver/fii_dii_daily.parquet atomically."""
    if store_path.exists():
        existing = pl.read_parquet(store_path)
        new_dates = new_rows["trade_date"].to_list()
        combined = pl.concat(
            [existing.filter(~pl.col("trade_date").is_in(new_dates)), new_rows],
            how="vertical_relaxed",
        ).sort("trade_date")
    else:
        combined = new_rows.sort("trade_date")

    atomic_write_parquet(combined, store_path)
    return combined


def seed_fii_dii_from_csv(csv_path: Path, store_path: Path) -> pl.DataFrame:
    """
    One-time historical seeder (2018-2026) from an archived CSV containing
    columns: trade_date, fii_net_cr, dii_net_cr.
    """
    raw = pl.read_csv(csv_path, infer_schema_length=0)
    raw = raw.rename({c: c.strip().lower() for c in raw.columns})
    parsed = pl.DataFrame(
        [
            {
                "trade_date": _parse_any_date(r["trade_date"]),
                "fii_net_cr": _parse_float_str(r["fii_net_cr"]),
                "dii_net_cr": _parse_float_str(r["dii_net_cr"]),
            }
            for r in raw.to_dicts()
        ],
        schema={"trade_date": pl.Utf8, "fii_net_cr": pl.Float64, "dii_net_cr": pl.Float64},
    )
    return upsert_fii_dii_history(parsed, store_path)


def fetch_latest_fii_dii(
    fetcher: HttpFetcher,
    raw_dir: Path,
    silver_dir: Path,
    as_of_date: str,
) -> pl.DataFrame:
    """Fetch today's NSE FII/DII activity JSON, archive raw bytes, and upsert into silver."""
    payload = fetch_or_load_raw(
        fetcher=fetcher,
        url=NSE_FII_DII_URL,
        raw_path=raw_dir / "nse" / f"fii_dii_{as_of_date}.json",
        prime_url="https://www.nseindia.com/reports/fii-dii",
    )
    daily_df = parse_nse_fii_dii_json(payload)
    return upsert_fii_dii_history(daily_df, silver_dir / "fii_dii_daily.parquet")


def fetch_yfinance_macro(start_date: str, end_date: str) -> pl.DataFrame:
    """
    Download Nifty 500 (^CRSLDX), India VIX (^INDIAVIX), USDINR=X, and
    LIQUIDCASE.NS (with LIQUIDBEES.NS pre-2024 fallback) from yfinance.
    """
    import pandas as pd
    import yfinance as yf  # lazy import keeps offline unit tests fast

    tickers = list(MACRO_TICKERS.values())
    raw = yf.download(
        tickers=tickers,
        start=start_date,
        end=end_date,
        interval="1d",
        auto_adjust=False,
        progress=False,
        group_by="ticker",
    )
    if raw is None or raw.empty:
        raise ValueError(f"yfinance returned empty macro frame for {start_date}..{end_date}")

    series_map: dict[str, pd.Series] = {}
    for col_name, ticker in MACRO_TICKERS.items():
        if isinstance(raw.columns, pd.MultiIndex):
            if ticker in raw.columns.get_level_values(0):
                sub = raw[ticker]
                series_map[col_name] = sub["Close"] if "Close" in sub.columns else sub.iloc[:, 0]
            elif "Close" in raw.columns.get_level_values(0) and ticker in raw["Close"].columns:
                series_map[col_name] = raw["Close"][ticker]
        elif "Close" in raw.columns:
            series_map[col_name] = raw["Close"]

    pdf = pd.DataFrame(series_map)
    pdf.index = pd.to_datetime(pdf.index).strftime("%Y-%m-%d")
    pdf.index.name = "trade_date"
    pdf = pdf.reset_index()

    df = pl.from_pandas(pdf)
    for col_name in MACRO_TICKERS:
        if col_name not in df.columns:
            df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias(col_name))

    return (
        df.sort("trade_date")
        .with_columns(
            [
                pl.col("nifty500_close").cast(pl.Float64),
                pl.col("india_vix").cast(pl.Float64).forward_fill(),
                pl.col("usdinr").cast(pl.Float64).forward_fill(),
                pl.coalesce([pl.col("liquidcase_close").cast(pl.Float64), pl.col("liquidbees_close").cast(pl.Float64)])
                .forward_fill()
                .fill_null(1000.0)
                .alias("liquidcase_close"),
            ]
        )
        .filter(pl.col("nifty500_close").is_not_null())
        .select(["trade_date", "nifty500_close", "india_vix", "usdinr", "liquidcase_close"])
    )


def compute_nse_daily_turnover_from_eod(silver_dir: Path) -> pl.DataFrame:
    """Aggregate total NSE EQ cash-market daily turnover (INR Cr) from local Bhavcopy Parquet."""
    eod_dir = silver_dir / "nse_eod_daily"
    files = list(eod_dir.glob("*.parquet"))
    if not files:
        return pl.DataFrame(schema={"trade_date": pl.Utf8, "nse_total_turnover_cr": pl.Float64})

    return (
        pl.scan_parquet(str(eod_dir / "*.parquet"))
        .group_by("trade_date")
        .agg((pl.col("turnover_inr").sum() / 1e7).alias("nse_total_turnover_cr"))
        .sort("trade_date")
        .collect()
    )


def build_nse_macro_daily(
    macro_yf_df: pl.DataFrame,
    fii_dii_df: pl.DataFrame | None,
    eod_turnover_df: pl.DataFrame | None,
    output_path: Path | None = None,
    default_turnover_cr: float = 100_000.0,
) -> pl.DataFrame:
    """
    Assemble data/silver/nse_macro_daily.parquet with the exact schema expected
    by src/engine/feature_builder.py.
    """
    df = macro_yf_df.sort("trade_date")

    if fii_dii_df is not None and not fii_dii_df.is_empty():
        df = df.join(fii_dii_df.select(["trade_date", "fii_net_cr", "dii_net_cr"]), on="trade_date", how="left")
    else:
        df = df.with_columns(
            [pl.lit(0.0).alias("fii_net_cr"), pl.lit(0.0).alias("dii_net_cr")]
        )

    if eod_turnover_df is not None and not eod_turnover_df.is_empty():
        df = df.join(eod_turnover_df, on="trade_date", how="left")
    else:
        df = df.with_columns(pl.lit(default_turnover_cr).alias("nse_total_turnover_cr"))

    final = (
        df.with_columns(
            [
                pl.col("fii_net_cr").fill_null(0.0).cast(pl.Float64),
                pl.col("dii_net_cr").fill_null(0.0).cast(pl.Float64),
                pl.col("nse_total_turnover_cr").forward_fill().fill_null(default_turnover_cr).cast(pl.Float64),
            ]
        )
        .select(
            [
                "trade_date",
                "nifty500_close",
                "india_vix",
                "usdinr",
                "fii_net_cr",
                "dii_net_cr",
                "nse_total_turnover_cr",
                "liquidcase_close",
            ]
        )
        .sort("trade_date")
    )

    if output_path is not None:
        atomic_write_parquet(final, output_path)
    return final


def build_split_adj_factor_series(
    trade_dates: Iterable[str],
    splits_by_ex_date: dict[str, float],
) -> dict[str, float]:
    """
    Compute reverse-cumulative split adjustment factor per trading date.
    Convention: For a 2:1 split (ratio=2.0) on ex_date, dates strictly before ex_date
    get adj_factor = 0.5 and dates on/after ex_date get adj_factor = 1.0, so
    `adj_close = close * adj_factor` stays continuous across splits.
    """
    valid_splits = sorted((d, float(r)) for d, r in splits_by_ex_date.items() if float(r) > 0)
    out: dict[str, float] = {}
    for td in trade_dates:
        factor = 1.0
        for ex_dt, ratio in valid_splits:
            if td < ex_dt:
                factor /= ratio
        out[td] = factor
    return out


def fetch_yfinance_splits_for_symbol(nse_symbol: str) -> dict[str, float]:
    """Fetch historical stock split/bonus ratios for an NSE ticker via yfinance (<SYMBOL>.NS)."""
    import yfinance as yf

    splits = yf.Ticker(f"{nse_symbol.strip().upper()}.NS").splits
    if splits is None or splits.empty:
        return {}
    return {idx.strftime("%Y-%m-%d"): float(val) for idx, val in splits.items() if float(val) > 0}


def reapply_split_factors_to_silver_eod(
    silver_dir: Path,
    splits_by_isin: dict[str, dict[str, float]],
) -> int:
    """
    Retroactively update `adj_factor` and `adj_close` across all year-partitioned
    nse_eod_daily Parquet files whenever new corporate splits occur.
    """
    eod_dir = silver_dir / "nse_eod_daily"
    updated_files = 0
    for pq_file in sorted(eod_dir.glob("*.parquet")):
        df = pl.read_parquet(pq_file)
        if df.is_empty():
            continue

        factor_rows: list[dict[str, object]] = []
        present_isins = set(df["isin"].unique().to_list())
        for isin, split_map in splits_by_isin.items():
            if isin not in present_isins or not split_map:
                continue
            dates = df.filter(pl.col("isin") == isin)["trade_date"].unique().to_list()
            for td, fac in build_split_adj_factor_series(dates, split_map).items():
                factor_rows.append({"isin": isin, "trade_date": td, "new_adj_factor": fac})

        if not factor_rows:
            continue

        fac_df = pl.DataFrame(factor_rows)
        patched = (
            df.join(fac_df, on=["isin", "trade_date"], how="left")
            .with_columns(pl.coalesce([pl.col("new_adj_factor"), pl.col("adj_factor")]).alias("adj_factor"))
            .with_columns((pl.col("close") * pl.col("adj_factor")).alias("adj_close"))
            .drop("new_adj_factor")
        )
        atomic_write_parquet(patched, pq_file)
        updated_files += 1
    return updated_files


def sync_nse_macro_warehouse(
    fetcher: HttpFetcher,
    data_root: Path,
    start_date: str,
    end_date: str,
) -> pl.DataFrame:
    """End-to-end macro refresh: yfinance macro + live NSE FII/DII append + EOD turnover join."""
    raw_dir = data_root / "raw"
    silver_dir = data_root / "silver"

    fii_path = silver_dir / "fii_dii_daily.parquet"
    try:
        fii_df = fetch_latest_fii_dii(fetcher, raw_dir, silver_dir, as_of_date=end_date)
    except Exception:
        fii_df = pl.read_parquet(fii_path) if fii_path.exists() else None

    yf_df = fetch_yfinance_macro(start_date=start_date, end_date=end_date)
    turn_df = compute_nse_daily_turnover_from_eod(silver_dir)
    return build_nse_macro_daily(
        macro_yf_df=yf_df,
        fii_dii_df=fii_df,
        eod_turnover_df=turn_df,
        output_path=silver_dir / "nse_macro_daily.parquet",
    )