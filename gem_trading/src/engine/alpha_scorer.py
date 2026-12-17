from __future__ import annotations

import math
from dataclasses import dataclass

from src.contracts import RadarSnapshot, SignalTicket


@dataclass(frozen=True)
class NseStockFeatures:
    isin: str
    symbol: str
    sector: str
    close_inr: float
    sma50_inr: float
    sma200_inr: float
    atr10_inr: float
    atr20_inr: float
    atr50_inr: float
    ret_12m_1m: float              # (P_{t-21} / P_{t-252}) - 1
    ret_6m_1m: float               # (P_{t-21} / P_{t-126}) - 1
    vol_126d_ann: float            # Annualized 126d log-return std dev
    median_turnover_20d_cr: float
    circuit_days_63d: int
    roe_ttm_pct: float
    ocf_or_fin_eps_ok: bool        # OCF > 0 (or non-negative YoY EPS for banks/NBFCs)
    # Tactical-specific weekly features
    prior_20d_high_inr: float
    week_high_inr: float
    week_low_inr: float
    vol_ratio_20d: float           # week/day volume / 20d avg
    deliv_qty_ratio_20d: float     # deliv_qty / 20d avg deliv_qty
    deliv_pct_above_median: bool
    rs_63d_vs_nifty500: float
    sector_rs_63d_positive: bool
    is_asm_gsm_blocked: bool = False


@dataclass(frozen=True)
class CryptoAssetFeatures:
    pair: str                      # e.g., BTCUSDT, ETHUSDT, SOLUSDT
    symbol: str
    close_usd: float
    sma100_usd: float
    atr20_usd: float
    avg_spot_vol_30d_usd: float
    ret_90d: float
    vol_60d_ann: float


def score_nse_core_universe(
    stocks: list[NseStockFeatures],
    quarantined_isins: set[str],
    active_ticket_inr: float,
    rf_annual: float = 0.065,
    vol_floor: float = 0.18,
    apply_price_cap: bool = True,
) -> list[tuple[float, float, NseStockFeatures]]:
    """
    Score all eligible NSE Core stocks descending by Q_core.
    Returns list of (q_score, percentile_rank_in_0_1, features) where 0.0 is #1 rank.
    """
    max_unit_price = 0.60 * active_ticket_inr if apply_price_cap else float("inf")
    scored: list[tuple[float, NseStockFeatures]] = []

    for s in stocks:
        if s.isin in quarantined_isins or s.is_asm_gsm_blocked:
            continue
        if s.median_turnover_20d_cr < 10.0 or s.close_inr < 50.0:
            continue
        if s.close_inr > max_unit_price:
            continue
        if s.circuit_days_63d > 5:
            continue
        if s.roe_ttm_pct < 12.0 or not s.ocf_or_fin_eps_ok:
            continue
        if s.close_inr <= s.sma200_inr or s.ret_12m_1m <= 0.0 or s.ret_6m_1m <= 0.0:
            continue

        denom = max(s.vol_126d_ann, vol_floor)
        q_score = 0.5 * ((s.ret_12m_1m - rf_annual) / denom) + 0.5 * ((s.ret_6m_1m - 0.5 * rf_annual) / denom)
        scored.append((q_score, s))

    scored.sort(key=lambda item: item[0], reverse=True)
    n = len(scored)
    return [
        (q, (idx / max(1, n - 1)) if n > 1 else 0.0, s)
        for idx, (q, s) in enumerate(scored)
    ]


def score_nse_core_candidates(
    stocks: list[NseStockFeatures],
    quarantined_isins: set[str],
    active_ticket_inr: float,
    rf_annual: float = 0.065,
    vol_floor: float = 0.18,
    max_per_sector: int = 2,
    top_decile_frac: float = 0.10,
) -> list[SignalTicket]:
    """Stage 1 v2.0 NSE Core Compounder ranker (bypasses sector cap when sector == 'UNKNOWN')."""
    ranked = score_nse_core_universe(
        stocks=stocks,
        quarantined_isins=quarantined_isins,
        active_ticket_inr=active_ticket_inr,
        rf_annual=rf_annual,
        vol_floor=vol_floor,
        apply_price_cap=True,
    )
    if not ranked:
        return []

    cutoff = max(1, math.ceil(len(ranked) * top_decile_frac))
    top_slice = ranked[:cutoff]

    tickets: list[SignalTicket] = []
    sector_counts: dict[str, int] = {}
    for q_score, _, s in top_slice:
        # Phase 1 fix: never truncate the entire universe to 2 stocks when fundamentals/sector CSV is missing
        if s.sector != "UNKNOWN":
            if sector_counts.get(s.sector, 0) >= max_per_sector:
                continue
            sector_counts[s.sector] = sector_counts.get(s.sector, 0) + 1

        max_entry = round(s.close_inr + min(0.5 * s.atr20_inr, 0.03 * s.close_inr), 2)
        chandelier_stop = s.close_inr - 3.0 * s.atr20_inr
        catastrophe_floor = s.close_inr * 0.80
        init_stop = round(max(chandelier_stop, catastrophe_floor), 2)

        tickets.append(
            SignalTicket(
                sleeve="nse_core",
                symbol=s.symbol,
                isin_or_pair=s.isin,
                score=round(q_score, 4),
                ref_price_inr=s.close_inr,
                max_entry_price_inr=max_entry,
                initial_stop_inr=init_stop,
            )
        )
    return tickets

def score_nse_tactical_candidates(
    stocks: list[NseStockFeatures],
    nse_radar: RadarSnapshot,
    quarantined_isins: set[str],
    active_ticket_inr: float,
    vcp_ratio_max: float = 0.75,
    max_ext_atr: float = 1.5,
    min_viable_ticket_inr: float = 5000.0,
) -> list[SignalTicket]:
    """Stage 1 v2.0 NSE Tactical VCP + Delivery Surge scorer (Expansion-only)."""
    if nse_radar.state != "EXPANSION" or active_ticket_inr < min_viable_ticket_inr:
        return []

    max_unit_price = 0.60 * active_ticket_inr
    qualified: list[NseStockFeatures] = []

    for s in stocks:
        if s.isin in quarantined_isins or s.is_asm_gsm_blocked:
            continue
        if s.median_turnover_20d_cr < 10.0 or s.close_inr < 50.0 or s.close_inr > max_unit_price:
            continue
        if s.circuit_days_63d > 5 or s.atr50_inr <= 0 or s.atr20_inr <= 0:
            continue

        # 1. Trend alignment + VCP coil
        if not (s.close_inr > s.sma50_inr > s.sma200_inr):
            continue
        if (s.atr10_inr / s.atr50_inr) > vcp_ratio_max:
            continue

        # 2. Breakout + Delivery Surge
        if s.close_inr <= s.prior_20d_high_inr:
            continue
        if s.vol_ratio_20d < 1.5 or s.deliv_qty_ratio_20d < 1.8 or not s.deliv_pct_above_median:
            continue

        # 3. Anti-Chase Extension Cap (Stage 1 v2.0)
        if (s.close_inr - s.prior_20d_high_inr) > max_ext_atr * s.atr20_inr:
            continue

        # 4. Closing-Range Confirmation (top 35% of weekly range blocks promoter dumps)
        wk_range = s.week_high_inr - s.week_low_inr
        if wk_range > 0:
            close_pos = (s.close_inr - s.week_low_inr) / wk_range
            if close_pos < 0.65:
                continue

        # 5. Sector RS Tailwind Gate
        if not s.sector_rs_63d_positive:
            continue

        qualified.append(s)

    # Tie-breaker: highest 63-day RS against Nifty 500
    qualified.sort(key=lambda s: s.rs_63d_vs_nifty500, reverse=True)

    tickets: list[SignalTicket] = []
    for s in qualified:
        max_entry = round(s.close_inr + min(0.5 * s.atr20_inr, 0.02 * s.close_inr), 2)
        hard_stop = round(max(s.close_inr - 2.0 * s.atr20_inr, s.close_inr * 0.92), 2)
        tickets.append(
            SignalTicket(
                sleeve="nse_tact",
                symbol=s.symbol,
                isin_or_pair=s.isin,
                score=round(s.rs_63d_vs_nifty500, 4),
                ref_price_inr=s.close_inr,
                max_entry_price_inr=max_entry,
                initial_stop_inr=hard_stop,
            )
        )
    return tickets


def score_crypto_candidates(
    assets: list[CryptoAssetFeatures],
    crp_radar: RadarSnapshot,
    usdinr: float,
    satellite_hurdle: float = 0.50,
    max_satellites: int = 2,
) -> list[SignalTicket]:
    """Stage 1 v2.0 Crypto Macro Core scorer (BTC anchor + +0.50 VDA-adjusted satellite bar)."""
    if crp_radar.state == "STRESS":
        return []

    btc = next((a for a in assets if a.pair == "BTCUSDT"), None)
    if btc is None:
        return []

    tickets: list[SignalTicket] = []
    btc_inr = round(btc.close_usd * usdinr, 2)
    btc_stop = round(max((btc.close_usd - 3.5 * btc.atr20_usd) * usdinr, btc_inr * 0.75), 2)
    tickets.append(
        SignalTicket(
            sleeve="crypto_core",
            symbol="BTC",
            isin_or_pair="BTCUSDT",
            score=1.0,  # Permanent anchor when Crypto Radar != STRESS
            ref_price_inr=btc_inr,
            max_entry_price_inr=round(btc_inr * 1.03, 2),
            initial_stop_inr=btc_stop,
        )
    )

    satellites: list[tuple[float, CryptoAssetFeatures]] = []
    for a in assets:
        if a.pair == "BTCUSDT":
            continue
        if a.avg_spot_vol_30d_usd < 50_000_000.0 or a.close_usd <= a.sma100_usd or a.vol_60d_ann <= 0:
            continue
        q_crp = (a.ret_90d - btc.ret_90d) / a.vol_60d_ann
        if q_crp >= satellite_hurdle:
            satellites.append((q_crp, a))

    satellites.sort(key=lambda item: item[0], reverse=True)
    for q_crp, a in satellites[:max_satellites]:
        px_inr = round(a.close_usd * usdinr, 2)
        stop_inr = round(max((a.close_usd - 3.5 * a.atr20_usd) * usdinr, px_inr * 0.75), 2)
        tickets.append(
            SignalTicket(
                sleeve="crypto_core",
                symbol=a.symbol,
                isin_or_pair=a.pair,
                score=round(q_crp, 4),
                ref_price_inr=px_inr,
                max_entry_price_inr=round(px_inr * 1.03, 2),
                initial_stop_inr=stop_inr,
            )
        )
    return tickets