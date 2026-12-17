from __future__ import annotations

import math
from datetime import date, timedelta
from pathlib import Path
from typing import Iterable

import polars as pl

from src.backtest.simulator import WeeklyMarketFrame
from src.engine.alpha_scorer import CryptoAssetFeatures, NseStockFeatures
from src.engine.regime_radar import CryptoRadarInputs, NseRadarInputs

FINANCIAL_SECTORS = {"NIFTY_BANK", "NIFTY_FIN_SERVICE", "BANKS", "NBFC", "FINANCIALS"}


def _rolling_pct_rank(series: pl.Series, window: int, min_samples: int = 30) -> pl.Series:
    """Strictly backward-looking empirical percentile rank of the latest value in [0, 1]."""
    vals = series.to_list()
    out: list[float | None] = []
    for i, cur in enumerate(vals):
        if cur is None or math.isnan(cur):
            out.append(None)
            continue
        start = max(0, i - window + 1)
        slice_vals = [v for v in vals[start : i + 1] if v is not None and not math.isnan(v)]
        if len(slice_vals) < min_samples:
            out.append(None)
            continue
        le_count = sum(1 for v in slice_vals if v <= cur)
        out.append(le_count / len(slice_vals))
    return pl.Series(name=f"{series.name}_pct", values=out, dtype=pl.Float64)


def compute_nse_equity_features(
    eod_df: pl.DataFrame,
    fundamentals_df: pl.DataFrame | None = None,
    nifty500_daily_df: pl.DataFrame | None = None,
    as_of_date: str | None = None,
    sector_map: dict[str, str] | None = None,
) -> pl.DataFrame:
    """
    Compute split-adjusted SMAs, ATR10/20/50, 12m-1m & 6m-1m momentum, 126d vol,
    20d breakout pivots, delivery surges, 63d circuit counts, and PIT fundamentals.
    """
    df = eod_df.with_columns(pl.col("trade_date").str.to_date("%Y-%m-%d"))
    if as_of_date is not None:
        df = df.filter(pl.col("trade_date") <= date.fromisoformat(as_of_date))

    df = df.sort(["isin", "trade_date"])

    # 1. Scale OHLC into split-adjusted space for corporate-action-safe indicators
    df = df.with_columns(
        [
            (pl.col("open") * pl.col("adj_factor")).alias("adj_open"),
            (pl.col("high") * pl.col("adj_factor")).alias("adj_high"),
            (pl.col("low") * pl.col("adj_factor")).alias("adj_low"),
            pl.col("adj_close").shift(1).over("isin").alias("prev_adj_close"),
        ]
    )

    # 2. True Range & Log Returns
    df = df.with_columns(
        [
            pl.max_horizontal(
                pl.col("adj_high") - pl.col("adj_low"),
                (pl.col("adj_high") - pl.col("prev_adj_close")).abs(),
                (pl.col("adj_low") - pl.col("prev_adj_close")).abs(),
            ).alias("adj_tr"),
            (pl.col("adj_close") / pl.col("prev_adj_close")).log().alias("log_ret"),
            (pl.col("turnover_inr") / 1e7).alias("turnover_cr"),
        ]
    )

    # 3. Rolling technical, volatility, momentum & delivery indicators per ISIN
    df = df.with_columns(
        [
            pl.col("adj_close").rolling_mean(50).over("isin").alias("adj_sma50"),
            pl.col("adj_close").rolling_mean(200).over("isin").alias("adj_sma200"),
            pl.col("adj_tr").rolling_mean(10).over("isin").alias("adj_atr10"),
            pl.col("adj_tr").rolling_mean(20).over("isin").alias("adj_atr20"),
            pl.col("adj_tr").rolling_mean(50).over("isin").alias("adj_atr50"),
            # 12m-1m and 6m-1m momentum (skipping most recent 21 trading days)
            (
                pl.col("adj_close").shift(21).over("isin")
                / pl.col("adj_close").shift(252).over("isin")
                - 1.0
            ).alias("ret_12m_1m"),
            (
                pl.col("adj_close").shift(21).over("isin")
                / pl.col("adj_close").shift(126).over("isin")
                - 1.0
            ).alias("ret_6m_1m"),
            (pl.col("adj_close") / pl.col("adj_close").shift(63).over("isin") - 1.0).alias("ret_63d"),
            (pl.col("log_ret").rolling_std(126).over("isin") * math.sqrt(252.0)).alias("vol_126d_ann"),
            pl.col("turnover_cr").rolling_median(20).over("isin").alias("median_turnover_20d_cr"),
            pl.col("hit_circuit_flag").cast(pl.Int32).rolling_sum(63).over("isin").alias("circuit_days_63d"),
            # Strictly lagged 20-day high (excludes breakout day itself)
            pl.col("adj_high").rolling_max(20).shift(1).over("isin").alias("adj_prior_20d_high"),
            # 5-session weekly high/low for top-35% closing-range check
            pl.col("adj_high").rolling_max(5).over("isin").alias("adj_week_high"),
            pl.col("adj_low").rolling_min(5).over("isin").alias("adj_week_low"),
            # Volume & Demat Delivery Surges vs lagged 20-day baselines
            (pl.col("volume") / pl.col("volume").rolling_mean(20).shift(1).over("isin")).alias("vol_ratio_20d"),
            (pl.col("deliv_qty") / pl.col("deliv_qty").rolling_mean(20).shift(1).over("isin")).alias(
                "deliv_qty_ratio_20d"
            ),
            (pl.col("deliv_pct") >= pl.col("deliv_pct").rolling_median(20).shift(1).over("isin")).alias(
                "deliv_pct_above_median"
            ),
        ]
    )

    # 4. Rescale adjusted price/ATR levels back to point-in-time nominal INR
    inv_adj = 1.0 / pl.col("adj_factor")
    df = df.with_columns(
        [
            (pl.col("adj_sma50") * inv_adj).alias("sma50_inr"),
            (pl.col("adj_sma200") * inv_adj).alias("sma200_inr"),
            (pl.col("adj_atr10") * inv_adj).alias("atr10_inr"),
            (pl.col("adj_atr20") * inv_adj).alias("atr20_inr"),
            (pl.col("adj_atr50") * inv_adj).alias("atr50_inr"),
            (pl.col("adj_prior_20d_high") * inv_adj).alias("prior_20d_high_inr"),
            (pl.col("adj_week_high") * inv_adj).alias("week_high_inr"),
            (pl.col("adj_week_low") * inv_adj).alias("week_low_inr"),
        ]
    )

    # 5. Point-in-Time Fundamentals join strictly on filing_date <= trade_date
    if fundamentals_df is not None and not fundamentals_df.is_empty():
        fund = (
            fundamentals_df.with_columns(pl.col("filing_date").str.to_date("%Y-%m-%d"))
            .sort(["isin", "filing_date"])
            .select(["isin", "filing_date", "roe_ttm", "ocf_ttm_cr", "eps_yoy_pct", "sector_index"])
        )
        df = df.sort(["isin", "trade_date"]).join_asof(
            fund,
            left_on="trade_date",
            right_on="filing_date",
            by="isin",
            strategy="backward",
            check_sortedness=False,
        )
    else:
        df = df.with_columns(
            [
                pl.lit(15.0).alias("roe_ttm"),
                pl.lit(1.0).alias("ocf_ttm_cr"),
                pl.lit(10.0).alias("eps_yoy_pct"),
                pl.lit(None, dtype=pl.Utf8).alias("sector_index"),
            ]
        )

    sec_fallback = sector_map or {}
    df = df.with_columns(
        [
            pl.coalesce(
                [
                    pl.col("sector_index"),
                    pl.col("symbol").replace_strict(sec_fallback, default="UNKNOWN"),
                ]
            ).alias("sector"),
            pl.col("roe_ttm").fill_null(0.0).alias("roe_ttm_pct"),
            pl.when(pl.col("sector_index").fill_null("").str.to_uppercase().is_in(list(FINANCIAL_SECTORS)))
            .then(pl.col("eps_yoy_pct").fill_null(-1.0) >= 0.0)
            .otherwise(pl.col("ocf_ttm_cr").fill_null(-1.0) > 0.0)
            .alias("ocf_or_fin_eps_ok"),
        ]
    )

    # 6. Stock & Sector 63-day Relative Strength vs Nifty 500
    if nifty500_daily_df is not None and not nifty500_daily_df.is_empty():
        idx_rs = (
            nifty500_daily_df.with_columns(pl.col("trade_date").str.to_date("%Y-%m-%d"))
            .sort("trade_date")
            .with_columns(
                (pl.col("nifty500_close") / pl.col("nifty500_close").shift(63) - 1.0).alias("nifty500_ret_63d")
            )
            .select(["trade_date", "nifty500_ret_63d"])
        )
        df = df.join(idx_rs, on="trade_date", how="left")
    else:
        df = df.with_columns(pl.lit(0.0).alias("nifty500_ret_63d"))

    sector_daily = df.group_by(["trade_date", "sector"]).agg(pl.col("ret_63d").mean().alias("sector_ret_63d"))
    df = df.join(sector_daily, on=["trade_date", "sector"], how="left").with_columns(
        [
            (pl.col("ret_63d") - pl.col("nifty500_ret_63d").fill_null(0.0)).alias("rs_63d_vs_nifty500"),
            pl.when(pl.col("sector") == "UNKNOWN")
            .then(pl.col("ret_63d").fill_null(-1.0) > pl.col("nifty500_ret_63d").fill_null(0.0))
            .otherwise(pl.col("sector_ret_63d").fill_null(-1.0) > pl.col("nifty500_ret_63d").fill_null(0.0))
            .alias("sector_rs_63d_positive"),
        ]
    )
    return df.sort(["trade_date", "isin"])


def compute_nse_macro_and_breadth(
    eq_feat_df: pl.DataFrame,
    macro_df: pl.DataFrame,
    quarantined_isins: set[str] | None = None,
) -> pl.DataFrame:
    """
    Compute daily Nifty 500 breadth (B_50, B_200, 15d thrust), VIX 252d percentile,
    and backward-winsorized turnover-normalized 20-day FII+DII z-scores.
    """
    q_set = list(quarantined_isins or set())
    breadth_daily = (
        eq_feat_df.filter(
            (~pl.col("isin").is_in(q_set))
            & pl.col("adj_sma50").is_not_null()
            & pl.col("adj_sma200").is_not_null()
        )
        .group_by("trade_date")
        .agg(
            [
                (pl.col("adj_close") > pl.col("adj_sma50")).mean().alias("breadth_50"),
                (pl.col("adj_close") > pl.col("adj_sma200")).mean().alias("breadth_200"),
            ]
        )
        .sort("trade_date")
        .with_columns(
            [
                ((pl.col("breadth_50") - pl.col("breadth_50").rolling_min(15)) * 100.0).alias(
                    "breadth_50_15d_gain_pp"
                ),
                pl.col("breadth_50").shift(5).alias("breadth_50_prev_week"),
                (pl.col("breadth_50") > pl.col("breadth_50").shift(5)).alias("breadth_advancing"),
                (
                    (pl.col("fii_net_cr").fill_null(0.0).abs() + pl.col("dii_net_cr").fill_null(0.0).abs())
                    .rolling_sum(20)
                    > 1e-6
                ).alias("has_flow_data"),
            ]
        )
    )

    mac = (
        macro_df.with_columns(pl.col("trade_date").str.to_date("%Y-%m-%d"))
        .sort("trade_date")
        .with_columns(
            [
                pl.col("nifty500_close").rolling_mean(200).alias("nifty500_sma200"),
                pl.col("nifty500_close").rolling_min(5).alias("nifty500_week_low"),
                pl.col("nifty500_close").rolling_max(5).alias("nifty500_week_high"),
                # Turnover-normalized daily net institutional flow (Stage 1 v2.0 patch)
                (
                    (pl.col("fii_net_cr").fill_null(0.0) + pl.col("dii_net_cr").fill_null(0.0))
                    / pl.col("nse_total_turnover_cr").clip(lower_bound=1.0)
                ).alias("norm_flow_daily"),
                (pl.col("fii_net_cr").fill_null(0.0).rolling_sum(20) > 0.0).alias("fii_20d_net_pos"),
                (pl.col("dii_net_cr").fill_null(0.0).rolling_sum(20) > 0.0).alias("dii_20d_net_pos"),
            ]
        )
        # Strictly backward rolling 5th-95th winsorization (neutralizes block deals without look-ahead)
        .with_columns(
            [
                pl.col("norm_flow_daily")
                .rolling_quantile(0.05, window_size=252, min_samples=30, interpolation="linear")
                .alias("flow_q05"),
                pl.col("norm_flow_daily")
                .rolling_quantile(0.95, window_size=252, min_samples=30, interpolation="linear")
                .alias("flow_q95"),
            ]
        )
        .with_columns(
            pl.col("norm_flow_daily")
            .clip(lower_bound=pl.col("flow_q05"), upper_bound=pl.col("flow_q95"))
            .alias("norm_flow_win")
        )
        .with_columns(pl.col("norm_flow_win").rolling_sum(20).alias("flow_20d_sum"))
        .with_columns(
            [
                (
                    (pl.col("flow_20d_sum") - pl.col("flow_20d_sum").rolling_mean(252, min_samples=30))
                    / pl.col("flow_20d_sum").rolling_std(252, min_samples=30).clip(lower_bound=1e-9)
                ).alias("flow_z_20d"),
                (pl.col("nifty500_close") / pl.col("nifty500_sma200")).alias("nifty500_vs_sma200"),
            ]
        )
    )

    vix_pct = _rolling_pct_rank(mac["india_vix"], window=252, min_samples=30).alias("vix_252d_pct")
    mac = mac.with_columns(vix_pct)
    return mac.join(breadth_daily, on="trade_date", how="left").sort("trade_date")


def compute_crypto_features(crypto_df: pl.DataFrame, as_of_date: str | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Compute per-asset crypto features (SMA100, ATR20, 90d return, 60d vol, 30d spot vol)
    and BTC macro radar series (SMA50/200, 7d funding percentile, 30d stablecoin change).
    """
    df = crypto_df.with_columns(pl.col("utc_date").str.to_date("%Y-%m-%d"))
    if as_of_date is not None:
        df = df.filter(pl.col("utc_date") <= date.fromisoformat(as_of_date))
    df = df.sort(["symbol", "utc_date"])

    if "funding_ann_pct" not in df.columns:
        df = df.with_columns((pl.col("funding_rate_daily_avg").fill_null(0.0) * 3.0 * 365.0 * 100.0).alias("funding_ann_pct"))
    if "stablecoin_30d_pct" not in df.columns:
        df = df.with_columns(
            (
                (pl.col("total_stablecoin_mcap_usd") / pl.col("total_stablecoin_mcap_usd").shift(30).over("symbol") - 1.0)
                * 100.0
            ).alias("stablecoin_30d_pct")
        )

    df = df.with_columns(pl.col("close_usd").shift(1).over("symbol").alias("prev_close_usd")).with_columns(
        [
            pl.max_horizontal(
                pl.col("high_usd") - pl.col("low_usd"),
                (pl.col("high_usd") - pl.col("prev_close_usd")).abs(),
                (pl.col("low_usd") - pl.col("prev_close_usd")).abs(),
            ).alias("tr_usd"),
            (pl.col("close_usd") / pl.col("prev_close_usd")).log().alias("log_ret"),
        ]
    ).with_columns(
        [
            pl.col("close_usd").rolling_mean(50).over("symbol").alias("sma50_usd"),
            pl.col("close_usd").rolling_mean(100).over("symbol").alias("sma100_usd"),
            pl.col("close_usd").rolling_mean(200).over("symbol").alias("sma200_usd"),
            pl.col("tr_usd").rolling_mean(20).over("symbol").alias("atr20_usd"),
            pl.col("volume_usd").rolling_mean(30).over("symbol").alias("avg_spot_vol_30d_usd"),
            (pl.col("close_usd") / pl.col("close_usd").shift(90).over("symbol") - 1.0).alias("ret_90d"),
            (pl.col("log_ret").rolling_std(60).over("symbol") * math.sqrt(365.0)).alias("vol_60d_ann"),
            pl.col("low_usd").rolling_min(7).over("symbol").alias("week_low_usd"),
            pl.col("high_usd").rolling_max(7).over("symbol").alias("week_high_usd"),
        ]
    )

    btc = (
        df.filter(pl.col("symbol") == "BTCUSDT")
        .sort("utc_date")
        .with_columns(pl.col("funding_ann_pct").rolling_mean(7).alias("funding_7d_ann_pct"))
    )
    fund_pct = _rolling_pct_rank(btc["funding_7d_ann_pct"], window=365, min_samples=30).alias("funding_7d_365d_pct")
    btc = btc.with_columns(fund_pct)
    return df, btc


def build_weekly_market_frames(
    silver_dir: Path,
    week_end_dates: Iterable[str],
    base_monthly_inflow_inr: float = 5000.0,
    payday_dom_min: int = 1,
    payday_dom_max: int = 7,
    quarantined_isins: set[str] | None = None,
    include_next_monday: bool = True,
) -> list[WeeklyMarketFrame]:
    """
    Assemble point-in-time WeeklyMarketFrame objects directly from data/silver/*.parquet
    for both Module E walk-forward backtests and Sunday live paper scans.
    """
    q_set = quarantined_isins or set()
    eod_glob = str(silver_dir / "nse_eod_daily" / "*.parquet")
    eod_raw = pl.read_parquet(eod_glob)
    macro_raw = pl.read_parquet(silver_dir / "nse_macro_daily.parquet")
    crypto_raw = pl.read_parquet(silver_dir / "crypto_daily.parquet")
    fund_path = silver_dir / "nse_fundamentals_pit.parquet"
    fund_raw = pl.read_parquet(fund_path) if fund_path.exists() else None

    eq_feat = compute_nse_equity_features(eod_raw, fundamentals_df=fund_raw, nifty500_daily_df=macro_raw)
    nse_macro = compute_nse_macro_and_breadth(eq_feat, macro_raw, quarantined_isins=q_set)
    crp_feat, btc_macro = compute_crypto_features(crypto_raw)

    nse_dates = sorted(nse_macro["trade_date"].to_list())
    frames: list[WeeklyMarketFrame] = []
    btc_consec_below_200 = 0
    paid_months: set[tuple[int, int]] = set()

    for wk_str in sorted(week_end_dates):
        wk_dt = date.fromisoformat(wk_str)
        prior_nse_dates = [d for d in nse_dates if d <= wk_dt]
        if not prior_nse_dates:
            continue
        fri_dt = prior_nse_dates[-1]
        week_start_dt = wk_dt - timedelta(days=6)

        # Next trading session strictly after Sunday (only populated in BACKTEST mode)
        next_mon_dt: date | None = None
        if include_next_monday:
            future_nse = [d for d in nse_dates if d > wk_dt]
            next_mon_dt = future_nse[0] if future_nse else None

        mac_row = nse_macro.filter(pl.col("trade_date") == fri_dt).to_dicts()[0]
        btc_slice = btc_macro.filter(pl.col("utc_date") <= wk_dt)
        if btc_slice.is_empty():
            continue
        btc_row = btc_slice.tail(1).to_dicts()[0]

        btc_close = float(btc_row["close_usd"])
        btc_sma200 = float(btc_row["sma200_usd"] or btc_close)
        if btc_close < btc_sma200:
            btc_consec_below_200 += 1
        else:
            btc_consec_below_200 = 0

        usdinr = float(mac_row["usdinr"] or 85.0)

        nse_radar_in = NseRadarInputs(
            week_end_date=wk_str,
            breadth_50=float(mac_row["breadth_50"] or 0.5),
            breadth_200=float(mac_row["breadth_200"] or 0.5),
            breadth_50_prev_week=float(mac_row["breadth_50_prev_week"] or mac_row["breadth_50"] or 0.5),
            breadth_50_15d_gain_pp=float(mac_row["breadth_50_15d_gain_pp"] or 0.0),
            nifty500_vs_sma200=float(mac_row["nifty500_vs_sma200"] or 1.0),
            india_vix=float(mac_row["india_vix"] or 15.0),
            vix_252d_pct=float(mac_row["vix_252d_pct"] or 0.5),
            flow_z_20d=float(mac_row["flow_z_20d"] or 0.0),
            fii_20d_net_pos=bool(mac_row["fii_20d_net_pos"]),
            dii_20d_net_pos=bool(mac_row["dii_20d_net_pos"]),
            breadth_advancing=bool(mac_row["breadth_advancing"]),
            has_flow_data=bool(mac_row.get("has_flow_data", False)),
        )

        crp_radar_in = CryptoRadarInputs(
            week_end_date=wk_str,
            btc_close=btc_close,
            btc_sma50=float(btc_row["sma50_usd"] or btc_close),
            btc_sma200=btc_sma200,
            btc_weeks_below_sma200=btc_consec_below_200,
            stablecoin_30d_pct=float(btc_row["stablecoin_30d_pct"] or 0.0),
            funding_7d_ann_pct=float(btc_row["funding_7d_ann_pct"] or 0.0),
            funding_7d_365d_pct=float(btc_row["funding_7d_365d_pct"] or 0.5),
        )

        # Build NseStockFeatures strictly from Friday close slice
        fri_eq = eq_feat.filter(pl.col("trade_date") == fri_dt)
        nse_stocks: list[NseStockFeatures] = []
        sunday_prices: dict[str, float] = {}

        for r in fri_eq.to_dicts():
            sunday_prices[r["isin"]] = float(r["close"])
            if any(
                r[k] is None or (isinstance(r[k], float) and math.isnan(r[k]))
                for k in ("sma50_inr", "sma200_inr", "atr10_inr", "atr20_inr", "atr50_inr", "ret_12m_1m", "ret_6m_1m", "vol_126d_ann")
            ):
                continue
            nse_stocks.append(
                NseStockFeatures(
                    isin=r["isin"],
                    symbol=r["symbol"],
                    sector=r["sector"],
                    close_inr=float(r["close"]),
                    sma50_inr=float(r["sma50_inr"]),
                    sma200_inr=float(r["sma200_inr"]),
                    atr10_inr=float(r["atr10_inr"]),
                    atr20_inr=float(r["atr20_inr"]),
                    atr50_inr=float(r["atr50_inr"]),
                    ret_12m_1m=float(r["ret_12m_1m"]),
                    ret_6m_1m=float(r["ret_6m_1m"]),
                    vol_126d_ann=float(r["vol_126d_ann"]),
                    median_turnover_20d_cr=float(r["median_turnover_20d_cr"] or 0.0),
                    circuit_days_63d=int(r["circuit_days_63d"] or 0),
                    roe_ttm_pct=float(r["roe_ttm_pct"] or 0.0),
                    ocf_or_fin_eps_ok=bool(r["ocf_or_fin_eps_ok"]),
                    prior_20d_high_inr=float(r["prior_20d_high_inr"] or r["close"]),
                    week_high_inr=float(r["week_high_inr"] or r["high"]),
                    week_low_inr=float(r["week_low_inr"] or r["low"]),
                    vol_ratio_20d=float(r["vol_ratio_20d"] or 0.0),
                    deliv_qty_ratio_20d=float(r["deliv_qty_ratio_20d"] or 0.0),
                    deliv_pct_above_median=bool(r["deliv_pct_above_median"]),
                    rs_63d_vs_nifty500=float(r["rs_63d_vs_nifty500"] or 0.0),
                    sector_rs_63d_positive=bool(r["sector_rs_63d_positive"]),
                )
            )

        # Build CryptoAssetFeatures as of Sunday close
        crp_latest = crp_feat.filter(pl.col("utc_date") <= wk_dt).group_by("symbol").tail(1)
        crypto_assets: list[CryptoAssetFeatures] = []
        for r in crp_latest.to_dicts():
            pair = r["symbol"]
            px_usd = float(r["close_usd"])
            sunday_prices[pair] = round(px_usd * usdinr, 2)
            if r["sma100_usd"] is None or r["atr20_usd"] is None or r["ret_90d"] is None or r["vol_60d_ann"] is None:
                continue
            crypto_assets.append(
                CryptoAssetFeatures(
                    pair=pair,
                    symbol=pair.replace("USDT", ""),
                    close_usd=px_usd,
                    sma100_usd=float(r["sma100_usd"]),
                    atr20_usd=float(r["atr20_usd"]),
                    avg_spot_vol_30d_usd=float(r["avg_spot_vol_30d_usd"] or 0.0),
                    ret_90d=float(r["ret_90d"]),
                    vol_60d_ann=float(r["vol_60d_ann"]),
                )
            )

        # Intraperiod daily lows for standing broker GTT checks
        intra_lows: dict[str, float] = {}
        eq_wk_lows = (
            eq_feat.filter((pl.col("trade_date") >= week_start_dt) & (pl.col("trade_date") <= fri_dt))
            .group_by("isin")
            .agg(pl.col("low").min().alias("min_low"))
        )
        for r in eq_wk_lows.to_dicts():
            intra_lows[r["isin"]] = float(r["min_low"])

        crp_wk_lows = (
            crp_feat.filter((pl.col("utc_date") >= week_start_dt) & (pl.col("utc_date") <= wk_dt))
            .group_by("symbol")
            .agg(pl.col("low_usd").min().alias("min_low_usd"))
        )
        for r in crp_wk_lows.to_dicts():
            intra_lows[r["symbol"]] = round(float(r["min_low_usd"]) * usdinr, 2)

        # Next-Monday execution opens (strictly for backtest fills)
        mon_opens: dict[str, float] = {}
        if next_mon_dt is not None:
            mon_eq = eq_feat.filter(pl.col("trade_date") == next_mon_dt).select(["isin", "open"])
            for r in mon_eq.to_dicts():
                mon_opens[r["isin"]] = float(r["open"])
            mon_crp = crp_feat.filter(pl.col("utc_date") == next_mon_dt).select(["symbol", "open_usd"])
            for r in mon_crp.to_dicts():
                mon_opens[r["symbol"]] = round(float(r["open_usd"]) * usdinr, 2)

        # Payday flag: fires once per calendar month on the first Sunday in [payday_dom_min, payday_dom_max]
        ym = (wk_dt.year, wk_dt.month)
        is_payday = (payday_dom_min <= wk_dt.day <= payday_dom_max) and (ym not in paid_months)
        if is_payday:
            paid_months.add(ym)

        frames.append(
            WeeklyMarketFrame(
                week_end_date=wk_str,
                is_payday=is_payday,
                inflow_inr=base_monthly_inflow_inr if is_payday else 0.0,
                nse_radar_in=nse_radar_in,
                crp_radar_in=crp_radar_in,
                nse_stocks=nse_stocks,
                crypto_assets=crypto_assets,
                usdinr=usdinr,
                nifty500_close=float(mac_row["nifty500_close"]),
                nifty500_week_low=float(mac_row["nifty500_week_low"] or mac_row["nifty500_close"]),
                nifty500_week_high=float(mac_row["nifty500_week_high"] or mac_row["nifty500_close"]),
                btc_week_low_usd=float(btc_row["week_low_usd"] or btc_close),
                btc_week_high_usd=float(btc_row["week_high_usd"] or btc_close),
                quarantined_isins=set(q_set),
                sunday_prices_inr=sunday_prices,
                intraperiod_lows_inr=intra_lows,
                monday_open_inr=mon_opens,
                monday_date=next_mon_dt.isoformat() if next_mon_dt else None,
                liquidcase_close=float(mac_row["liquidcase_close"]) if mac_row.get("liquidcase_close") is not None else None,
            )
        )
    return frames