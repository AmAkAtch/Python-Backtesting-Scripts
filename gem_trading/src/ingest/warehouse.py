from __future__ import annotations

import hashlib
import os
from datetime import date
from pathlib import Path

import polars as pl

from src.contracts import MarketDataProvider, SilverManifest
from src.ingest.crypto_feeds import fetch_crypto_bundle
from src.ingest.http_client import HttpFetcher
from src.ingest.nse_bhavcopy import fetch_nse_day


def atomic_write_parquet(df: pl.DataFrame, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".tmp.parquet")
    df.write_parquet(tmp_path, compression="zstd")
    os.replace(tmp_path, target)


def sha256_files(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        if p.exists():
            h.update(p.name.encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()


class LocalParquetWarehouse(MarketDataProvider):
    """Implements MarketDataProvider: raw archive -> atomic silver Parquet -> hashed manifest."""

    def __init__(
        self,
        fetcher: HttpFetcher,
        data_root: Path,
        crypto_symbols: list[str] | None = None,
    ) -> None:
        self.fetcher = fetcher
        self.raw_dir = data_root / "raw"
        self.silver_dir = data_root / "silver"
        self.crypto_symbols = crypto_symbols or ["BTCUSDT", "ETHUSDT", "SOLUSDT"]

    def upsert_nse_day(self, trade_date: date, adj_factors: dict[str, float] | None = None) -> list[str]:
        day_df, quarantined = fetch_nse_day(self.fetcher, self.raw_dir, trade_date, adj_factors=adj_factors)
        year_file = self.silver_dir / "nse_eod_daily" / f"year={trade_date.year}.parquet"

        if year_file.exists():
            existing = pl.read_parquet(year_file).filter(pl.col("trade_date") != trade_date.isoformat())
            combined = pl.concat([existing, day_df], how="vertical_relaxed").sort(["trade_date", "isin"])
        else:
            combined = day_df.sort(["trade_date", "isin"])

        atomic_write_parquet(combined, year_file)
        return quarantined

    def sync_as_of(self, as_of_date: str) -> SilverManifest:
        """Sync crypto bundle + hash all silver parquet partitions as of `as_of_date`."""
        crypto_df = fetch_crypto_bundle(
            self.fetcher,
            self.raw_dir,
            as_of_date=as_of_date,
            symbols=self.crypto_symbols,
        )
        crypto_file = self.silver_dir / "crypto_daily.parquet"
        atomic_write_parquet(crypto_df, crypto_file)

        silver_files = list(self.silver_dir.rglob("*.parquet"))
        row_counts: dict[str, int] = {}
        for f in silver_files:
            row_counts[str(f.relative_to(self.silver_dir))] = pl.scan_parquet(f).select(pl.len()).collect().item()

        return SilverManifest(
            as_of_date=as_of_date,
            content_hash=sha256_files(silver_files),
            row_counts=row_counts,
            quarantined_isins=(),
        )