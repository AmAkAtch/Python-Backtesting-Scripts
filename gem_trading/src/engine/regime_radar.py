from __future__ import annotations

from dataclasses import dataclass

from src.contracts import RadarSnapshot, RegimeState


@dataclass(frozen=True)
class NseRadarInputs:
    week_end_date: str
    breadth_50: float              # Share of Nifty 500 > SMA50 in [0, 1]
    breadth_200: float             # Share of Nifty 500 > SMA200 in [0, 1]
    breadth_50_prev_week: float
    breadth_50_15d_gain_pp: float  # Max 15-session jump in percentage points
    nifty500_vs_sma200: float      # close / sma200 ratio (e.g., 1.19)
    india_vix: float
    vix_252d_pct: float            # Percentile rank in [0, 1]
    flow_z_20d: float              # Winsorized, turnover-normalized 20d flow z-score
    fii_20d_net_pos: bool
    dii_20d_net_pos: bool
    breadth_advancing: bool
    has_flow_data: bool = True


@dataclass(frozen=True)
class CryptoRadarInputs:
    week_end_date: str
    btc_close: float
    btc_sma50: float
    btc_sma200: float
    btc_weeks_below_sma200: int    # Consecutive Sunday closes < SMA200 (incl. current)
    stablecoin_30d_pct: float      # 30-day global stablecoin mcap % change
    funding_7d_ann_pct: float      # 7-day rolling annualized BTC funding %
    funding_7d_365d_pct: float     # Percentile rank vs trailing 365 days in [0, 1]


@dataclass(frozen=True)
class RadarMemory:
    """Minimal persisted state from previous Sunday's regime_state row."""
    prev_state: RegimeState
    pending_state: RegimeState | None = None
    pending_weeks: int = 0


NSE_MULTIPLIERS: dict[RegimeState, float] = {
    "EXPANSION": 1.00,
    "CHOP": 0.50,
    "STRESS": 0.25,
}

CRYPTO_MULTIPLIERS: dict[RegimeState, float] = {
    "EXPANSION": 1.00,
    "CHOP": 0.50,
    "STRESS": 0.00,
}


def _apply_hysteresis(
    raw_state: RegimeState,
    memory: RadarMemory,
    hysteresis_weeks: int = 2,
) -> tuple[RegimeState, RadarMemory]:
    """Require `hysteresis_weeks` consecutive closes in `raw_state` for standard flips."""
    if raw_state == memory.prev_state:
        return memory.prev_state, RadarMemory(prev_state=memory.prev_state)

    if memory.pending_state == raw_state:
        new_count = memory.pending_weeks + 1
    else:
        new_count = 1

    if new_count >= hysteresis_weeks:
        return raw_state, RadarMemory(prev_state=raw_state)

    return memory.prev_state, RadarMemory(
        prev_state=memory.prev_state,
        pending_state=raw_state,
        pending_weeks=new_count,
    )


def evaluate_nse_radar(
    inp: NseRadarInputs,
    memory: RadarMemory,
    hysteresis_weeks: int = 2,
) -> tuple[RadarSnapshot, RadarMemory]:
    """Pure Stage 1 v2.1 NSE Regime Radar with graceful 2-pillar fallback when FII/DII is absent."""
    overrides: list[str] = []

    # 1. Breadth score (B_w)
    if inp.breadth_200 >= 0.55 and inp.breadth_50 >= 0.50:
        b_score = 1
    elif inp.breadth_200 <= 0.35 or inp.breadth_50 <= 0.25:
        b_score = -1
    else:
        b_score = 0

    # 2. Volatility score (V_w) + Stage 1 v2.1 Breadth-Gated VIX Cap
    if inp.vix_252d_pct >= 0.85 and inp.india_vix > 20.0:
        v_raw = -1
    elif inp.vix_252d_pct <= 0.65:
        v_raw = 1
    else:
        v_raw = 0

    if b_score == -1 and v_raw > 0:
        v_eff = 0
        overrides.append("VIX_BREADTH_CAP")
    else:
        v_eff = v_raw

    # 3. Flow Breadth Confirmation (F_w) — gracefully skipped if historical FII/DII is offline
    if inp.has_flow_data:
        if (inp.fii_20d_net_pos and inp.dii_20d_net_pos) or (inp.flow_z_20d >= 0.50 and inp.breadth_advancing):
            f_score = 1
        elif inp.flow_z_20d <= -1.00:
            f_score = -1
        else:
            f_score = 0
    else:
        f_score = 0
        overrides.append("FLOW_PILLAR_OFFLINE")

    composite = b_score + v_eff + f_score
    extended_narrow = inp.nifty500_vs_sma200 > 1.18 and inp.breadth_50 < inp.breadth_50_prev_week

    # Fast Override A: Cliff Defense (unanimous red across active pillars -> immediate Stress)
    cliff_threshold = -3 if inp.has_flow_data else -2
    if composite <= cliff_threshold:
        overrides.append("CLIFF_DEFENSE")
        next_mem = RadarMemory(prev_state="STRESS")
        return (
            RadarSnapshot(
                market="NSE",
                week_end_date=inp.week_end_date,
                state="STRESS",
                multiplier=NSE_MULTIPLIERS["STRESS"],
                sub_scores={"breadth": b_score, "vix_eff": v_eff, "flow": f_score, "composite": composite},
                override_flags=tuple(overrides),
            ),
            next_mem,
        )

    # Fast Override B: Breadth-Thrust Re-Entry (escape V-shaped crash cash drag from Stress)
    flow_ok_for_thrust = (inp.flow_z_20d >= 0.0) if inp.has_flow_data else True
    if memory.prev_state == "STRESS" and inp.breadth_50_15d_gain_pp >= 25.0 and flow_ok_for_thrust:
        overrides.append("BREADTH_THRUST")
        next_mem = RadarMemory(prev_state="EXPANSION")
        return (
            RadarSnapshot(
                market="NSE",
                week_end_date=inp.week_end_date,
                state="EXPANSION",
                multiplier=NSE_MULTIPLIERS["EXPANSION"],
                sub_scores={"breadth": b_score, "vix_eff": v_eff, "flow": f_score, "composite": composite},
                override_flags=tuple(overrides),
            ),
            next_mem,
        )

    # Standard State Mapping (2-pillar mode treats broken breadth b_score == -1 as raw Stress)
    is_raw_stress = (composite <= -2) if inp.has_flow_data else (b_score == -1 and v_eff <= 0)
    if is_raw_stress:
        raw_state: RegimeState = "STRESS"
    elif extended_narrow:
        overrides.append("EXTENSION_CHOP")
        raw_state = "CHOP"
    elif composite >= 1:
        raw_state = "EXPANSION"
    else:
        raw_state = "CHOP"

    final_state, next_mem = _apply_hysteresis(raw_state, memory, hysteresis_weeks=hysteresis_weeks)
    if final_state != raw_state:
        overrides.append(f"HYSTERESIS_HOLD:{raw_state}")

    return (
        RadarSnapshot(
            market="NSE",
            week_end_date=inp.week_end_date,
            state=final_state,
            multiplier=NSE_MULTIPLIERS[final_state],
            sub_scores={"breadth": b_score, "vix_eff": v_eff, "flow": f_score, "composite": composite},
            override_flags=tuple(overrides),
        ),
        next_mem,
    )

def evaluate_crypto_radar(
    inp: CryptoRadarInputs,
    memory: RadarMemory,
    hysteresis_weeks: int = 2,
) -> tuple[RadarSnapshot, RadarMemory]:
    """Pure Stage 1 v2.0/v2.1 Crypto Regime Radar with decoupled Hard Macro Veto."""
    overrides: list[str] = []

    # 1. BTC Macro Trend (T_w)
    if inp.btc_close > inp.btc_sma200 and inp.btc_sma50 >= 0.98 * inp.btc_sma200:
        t_score = 1
    elif inp.btc_close < inp.btc_sma200:
        t_score = -1
    else:
        t_score = 0

    # 2. Stablecoin Liquidity Impulse (L_w — Recovery Accelerator)
    if inp.stablecoin_30d_pct >= 1.5:
        l_score = 1
    elif inp.stablecoin_30d_pct <= -1.0:
        l_score = -1
    else:
        l_score = 0

    # 3. Adaptive Perpetual Funding Heat (K_w, Stage 1 v2.0 patch)
    if inp.funding_7d_365d_pct >= 0.90 and inp.funding_7d_ann_pct >= 20.0:
        k_score = -1
    elif inp.funding_7d_ann_pct <= 18.0:
        k_score = 1
    else:
        k_score = 0

    composite = t_score + l_score + k_score
    pct_below_sma200 = ((inp.btc_sma200 - inp.btc_close) / inp.btc_sma200) * 100.0 if inp.btc_sma200 > 0 else 0.0

    # Decoupled Hard Macro Veto (fires regardless of stablecoin growth)
    if inp.btc_weeks_below_sma200 >= 2 or pct_below_sma200 > 7.0:
        overrides.append("CRYPTO_MACRO_VETO")
        next_mem = RadarMemory(prev_state="STRESS")
        return (
            RadarSnapshot(
                market="CRYPTO",
                week_end_date=inp.week_end_date,
                state="STRESS",
                multiplier=CRYPTO_MULTIPLIERS["STRESS"],
                sub_scores={"trend": t_score, "liquidity": l_score, "funding": k_score, "composite": composite},
                override_flags=tuple(overrides),
            ),
            next_mem,
        )

    # Standard State Mapping
    if composite <= -2:
        raw_state: RegimeState = "STRESS"
    elif t_score == 1 and k_score == -1:
        overrides.append("FUNDING_OVERHEAT")
        raw_state = "CHOP"
    elif t_score == 1 and composite >= 1:
        raw_state = "EXPANSION"
    else:
        raw_state = "CHOP"

    final_state, next_mem = _apply_hysteresis(raw_state, memory, hysteresis_weeks=hysteresis_weeks)
    if final_state != raw_state:
        overrides.append(f"HYSTERESIS_HOLD:{raw_state}")

    return (
        RadarSnapshot(
            market="CRYPTO",
            week_end_date=inp.week_end_date,
            state=final_state,
            multiplier=CRYPTO_MULTIPLIERS[final_state],
            sub_scores={"trend": t_score, "liquidity": l_score, "funding": k_score, "composite": composite},
            override_flags=tuple(overrides),
        ),
        next_mem,
    )