from __future__ import annotations

import io
import zipfile
from datetime import date, datetime
from pathlib import Path

import polars as pl

from src.ingest.http_client import HttpFetcher, fetch_or_load_raw

NSE_SEC_BHAV_URL = "https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{ddmmyyyy}.csv"
NSE_UDIFF_URL = "https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{yyyymmdd}_F_0000.csv.zip"
NSE_LEGACY_BHAV_URL = (
    "https://nsearchives.nseindia.com/content/historical/EQUITIES/{yyyy}/{mon}/cm{dd}{mon}{yyyy}bhav.csv.zip"
)
UDIFF_CUTOVER_DATE = date(2024, 7, 8)


def fetch_nse_day(
    fetcher: HttpFetcher,
    raw_dir: Path,
    trade_date: date,
    adj_factors: dict[str, float] | None = None,
) -> tuple[pl.DataFrame, list[str]]:
    ddmmyyyy = trade_date.strftime("%d%m%Y")
    yyyymmdd = trade_date.strftime("%Y%m%d")

    sec_bytes = fetch_or_load_raw(
        fetcher,
        NSE_SEC_BHAV_URL.format(ddmmyyyy=ddmmyyyy),
        raw_dir / "nse" / f"sec_bhav_{yyyymmdd}.csv",
        prime_url="https://www.nseindia.com/",
    )

    if trade_date >= UDIFF_CUTOVER_DATE:
        bhav_url = NSE_UDIFF_URL.format(yyyymmdd=yyyymmdd)
        bhav_path = raw_dir / "nse" / f"udiff_bhav_{yyyymmdd}.csv.zip"
    else:
        mon = trade_date.strftime("%b").upper()
        bhav_url = NSE_LEGACY_BHAV_URL.format(yyyy=trade_date.year, mon=mon, dd=trade_date.strftime("%d"))
        bhav_path = raw_dir / "nse" / f"legacy_bhav_{yyyymmdd}.csv.zip"

    bhav_bytes = fetch_or_load_raw(
        fetcher,
        bhav_url,
        bhav_path,
        prime_url="https://www.nseindia.com/",
    )
    return parse_sec_bhavdata_with_isin(sec_bytes, bhav_bytes, trade_date, adj_factors=adj_factors)

def _parse_nse_date(raw_val: str) -> date:
    cleaned = raw_val.strip()
    for fmt in ("%d-%b-%Y", "%Y-%m-%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Unrecognized NSE DATE1 format: {raw_val!r}")


def parse_sec_bhavdata_with_isin(
    sec_csv_bytes: bytes,
    udiff_zip_bytes: bytes,
    expected_date: date,
    adj_factors: dict[str, float] | None = None,
) -> tuple[pl.DataFrame, list[str]]:
    """
    Parse NSE sec_bhavdata_full CSV, enforce DATE1 holiday guard, attach ISIN from
    UDiFF Bhavcopy, flag circuit hits, and quarantine corrupted rows.
    """
    # 1. Read & trim headers + string cells (NSE pads CSV fields with leading spaces)
    raw_sec = pl.read_csv(io.BytesIO(sec_csv_bytes), infer_schema_length=0)
    raw_sec = raw_sec.rename({c: c.strip().upper() for c in raw_sec.columns})
    raw_sec = raw_sec.with_columns([pl.col(c).str.strip_chars() for c in raw_sec.columns])

    if raw_sec.is_empty():
        raise ValueError(f"Empty sec_bhavdata_full file for {expected_date.isoformat()}")

    # 2. Holiday Guard: verify internal DATE1 matches requested trading date
    observed_dates = {_parse_nse_date(v) for v in raw_sec["DATE1"].unique().to_list()}
    if observed_dates != {expected_date}:
        raise ValueError(
            f"NSE holiday/stale file guard triggered: expected {expected_date.isoformat()}, "
            f"got {[d.isoformat() for d in sorted(observed_dates)]}"
        )

    # Filter strictly to EQ series (standard cash equities)
    eq_df = raw_sec.filter(pl.col("SERIES") == "EQ")

    # 3. Extract Symbol -> ISIN mapping from UDiFF ZIP archive
    with zipfile.ZipFile(io.BytesIO(udiff_zip_bytes)) as zf:
        csv_name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        udiff_raw = pl.read_csv(io.BytesIO(zf.read(csv_name)), infer_schema_length=0)

    udiff_raw = udiff_raw.rename({c: c.strip().upper() for c in udiff_raw.columns})
    sym_col = "TCKRSYMB" if "TCKRSYMB" in udiff_raw.columns else "SYMBOL"
    ser_col = "SCTYSRS" if "SCTYSRS" in udiff_raw.columns else "SERIES"
    isin_map = (
        udiff_raw.with_columns([pl.col(c).str.strip_chars() for c in (sym_col, ser_col, "ISIN")])
        .filter(pl.col(ser_col) == "EQ")
        .select([pl.col(sym_col).alias("SYMBOL"), pl.col("ISIN")])
        .unique(subset=["SYMBOL"])
    )

    joined = eq_df.join(isin_map, on="SYMBOL", how="left")

    # 4. Cast numerics safely (non-numeric '-' values become null for quarantine inspection)
    def _to_f64(col_name: str) -> pl.Expr:
        return pl.col(col_name).replace({"-": None, "": None}).cast(pl.Float64, strict=False)

    typed = joined.select(
        [
            pl.lit(expected_date.isoformat()).alias("trade_date"),
            pl.col("ISIN").alias("isin"),
            pl.col("SYMBOL").alias("symbol"),
            pl.col("SERIES").alias("series"),
            _to_f64("OPEN_PRICE").alias("open"),
            _to_f64("HIGH_PRICE").alias("high"),
            _to_f64("LOW_PRICE").alias("low"),
            _to_f64("CLOSE_PRICE").alias("close"),
            _to_f64("TTL_TRD_QNTY").alias("volume"),
            (_to_f64("TURNOVER_LACS") * 100_000.0).alias("turnover_inr"),
            _to_f64("DELIV_QTY").alias("deliv_qty"),
            _to_f64("DELIV_PER").alias("deliv_pct"),
        ]
    )

    # 5. Quarantine malformed rows instead of crashing the Sunday pipeline
    valid_mask = (
        pl.col("isin").is_not_null()
        & (pl.col("open") > 0)
        & (pl.col("high") > 0)
        & (pl.col("low") > 0)
        & (pl.col("close") > 0)
        & (pl.col("high") >= pl.col("low"))
        & pl.col("deliv_qty").is_not_null()
        & pl.col("deliv_pct").is_not_null()
    )

    bad_rows = typed.filter(~valid_mask)
    quarantined = sorted(
        {
            (r["isin"] or f"MISSING_ISIN:{r['symbol']}")
            for r in bad_rows.select(["isin", "symbol"]).to_dicts()
        }
    )

    clean = typed.filter(valid_mask)

    # 6. Apply corporate-action adjustment factor + detect daily circuit lock (open==high==low==close)
    factor_map = adj_factors or {}
    clean = clean.with_columns(
        [
            pl.col("isin").replace_strict(factor_map, default=1.0).alias("adj_factor"),
            (
                (pl.col("high") == pl.col("low"))
                & (pl.col("open") == pl.col("close"))
            ).alias("hit_circuit_flag"),
        ]
    ).with_columns((pl.col("close") * pl.col("adj_factor")).alias("adj_close"))

    return clean, quarantined


def fetch_nse_day(
    fetcher: HttpFetcher,
    raw_dir: Path,
    trade_date: date,
    adj_factors: dict[str, float] | None = None,
) -> tuple[pl.DataFrame, list[str]]:
    ddmmyyyy = trade_date.strftime("%d%m%Y")
    yyyymmdd = trade_date.strftime("%Y%m%d")

    sec_bytes = fetch_or_load_raw(
        fetcher,
        NSE_SEC_BHAV_URL.format(ddmmyyyy=ddmmyyyy),
        raw_dir / "nse" / f"sec_bhav_{yyyymmdd}.csv",
        prime_url="https://www.nseindia.com/",
    )
    udiff_bytes = fetch_or_load_raw(
        fetcher,
        NSE_UDIFF_URL.format(yyyymmdd=yyyymmdd),
        raw_dir / "nse" / f"udiff_bhav_{yyyymmdd}.csv.zip",
        prime_url="https://www.nseindia.com/",
    )
    return parse_sec_bhavdata_with_isin(sec_bytes, udiff_bytes, trade_date, adj_factors=adj_factors)