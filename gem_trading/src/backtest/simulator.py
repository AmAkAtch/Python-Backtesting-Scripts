from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Literal

from src.accounting.tax_ledger import SQLiteTaxLedger, get_indian_fy
from src.contracts import (
    FillEvent,
    PortfolioView,
    RadarSnapshot,
    RegimeState,
    RoutingPlan,
    SignalTicket,
    SleeveName,
    PercentageMetrics
)
from src.engine.alpha_scorer import (
    CryptoAssetFeatures,
    NseStockFeatures,
    score_crypto_candidates,
    score_nse_core_candidates,
    score_nse_tactical_candidates,
    score_nse_core_universe,
)
from src.engine.inflow_router import (
    AdaptiveInflowRouter,
    MarketPriceContext,
    TrancheMachineState,
    allocate_reserve_rails,
)
from src.engine.regime_radar import (
    CryptoRadarInputs,
    NseRadarInputs,
    RadarMemory,
    evaluate_crypto_radar,
    evaluate_nse_radar,
)
from src.engine.tax_hurdle import RotationCandidate, evaluate_tax_hurdle


@dataclass(frozen=True)
class StrategyConfig:
    """Locked Stage 1 v2.1 + Stage 2 v2.0 parameters (perturbable for ±20% stress tests)."""
    hysteresis_weeks: int = 2
    base_atr_mult: float = 2.0
    vcp_ratio_max: float = 0.75
    max_ext_atr: float = 1.5
    hurdle_buffer_pct: float = 1.5
    vol_floor: float = 0.18
    base_monthly_inflow_inr: float = 5000.0
    min_ticket_inr: float = 5000.0
    nse_dp_sell_fee_inr: float = 21.24
    nse_slippage_rate: float = 0.0035
    crypto_spread_rate: float = 0.0050
    crypto_tds_rate: float = 0.0100
    core_retention_top_frac: float = 0.35
    zero_reserve_yield: bool = False       # Set True for pure signal-alpha audit (no cash yield)
    liquid_etf_annual_yield: float = 0.063
    fast_bank_annual_yield: float = 0.060


@dataclass(frozen=True)
class WeeklyMarketFrame:
    """Point-in-time market snapshot as of Sunday close + Monday execution prices for backtest."""
    week_end_date: str
    is_payday: bool
    inflow_inr: float
    nse_radar_in: NseRadarInputs
    crp_radar_in: CryptoRadarInputs
    nse_stocks: list[NseStockFeatures]
    crypto_assets: list[CryptoAssetFeatures]
    usdinr: float
    nifty500_close: float
    nifty500_week_low: float
    nifty500_week_high: float
    btc_week_low_usd: float
    btc_week_high_usd: float
    quarantined_isins: set[str] = field(default_factory=set)
    # Mark-to-market & intraperiod lows (keyed by isin_or_pair)
    sunday_prices_inr: dict[str, float] = field(default_factory=dict)
    intraperiod_lows_inr: dict[str, float] = field(default_factory=dict)
    # Next-Monday execution open prices (used strictly in BACKTEST mode)
    monday_open_inr: dict[str, float] = field(default_factory=dict)
    monday_date: str | None = None
    liquidcase_close: float | None = None


@dataclass(frozen=True)
class ExitOrder:
    lot_id: int
    sleeve: SleeveName
    asset_class: Literal["NSE_EQ", "CRYPTO_VDA", "INR_LIQUID"]
    isin_or_pair: str
    symbol: str
    qty: float
    trigger_price_inr: float
    reason: str
    is_mandatory: bool


@dataclass(frozen=True)
class WeeklyEvaluation:
    """Unified output consumed identically by BacktestSimulator and Sunday Paper CLI."""
    week_end_date: str
    nse_radar: RadarSnapshot
    crp_radar: RadarSnapshot
    next_nse_mem: RadarMemory
    next_crp_mem: RadarMemory
    next_nse_tranche: TrancheMachineState
    next_crp_tranche: TrancheMachineState
    exit_orders: list[ExitOrder]
    routing_plan: RoutingPlan
    selected_tickets: dict[SleeveName, list[SignalTicket]]
    blocked_rotations: tuple[str, ...]


class DeskOrchestrator:
    """Single source of truth for weekly decisions across BACKTEST and PAPER modes."""

    def __init__(self, cfg: StrategyConfig | None = None) -> None:
        self.cfg = cfg or StrategyConfig()
        self.router = AdaptiveInflowRouter(
            base_monthly_inflow_inr=self.cfg.base_monthly_inflow_inr,
            min_ticket_inr=self.cfg.min_ticket_inr,
        )

    def evaluate_week(
        self,
        frame: WeeklyMarketFrame,
        ledger: SQLiteTaxLedger,
        nse_mem: RadarMemory,
        crp_mem: RadarMemory,
        nse_tranche: TrancheMachineState,
        crp_tranche: TrancheMachineState,
    ) -> WeeklyEvaluation:
        # 1. Layer 1 v2.1 Dual-Clock Regime Radars
        nse_radar, next_nse_mem = evaluate_nse_radar(
            frame.nse_radar_in, nse_mem, hysteresis_weeks=self.cfg.hysteresis_weeks
        )
        crp_radar, next_crp_mem = evaluate_crypto_radar(
            frame.crp_radar_in, crp_mem, hysteresis_weeks=self.cfg.hysteresis_weeks
        )

        # 2. Check open FIFO lots for GTT stops, trailing stops, Macro Vetoes & Tax-Hurdle exits
        open_lots = ledger.conn.execute(
            "SELECT * FROM tax_lots_fifo WHERE status = 'OPEN' AND qty_remaining > 1e-12"
        ).fetchall()

        exit_orders: list[ExitOrder] = []
        blocked_rotations: list[str] = []
        today = date.fromisoformat(frame.week_end_date)

        # Score universe at baseline ticket first to identify Core rank retention
        prelim_ticket = max(self.cfg.min_ticket_inr, frame.inflow_inr + ledger.get_bucket_balance("CASH_DUST"))
        core_ranked = score_nse_core_candidates(
            frame.nse_stocks,
            quarantined_isins=frame.quarantined_isins,
            active_ticket_inr=prelim_ticket,
            vol_floor=self.cfg.vol_floor,
        )
        # Full Core universe (without ticket price cap) for accurate Top-35% retention & score deltas
        full_core_ranked = score_nse_core_universe(
            frame.nse_stocks,
            quarantined_isins=frame.quarantined_isins,
            active_ticket_inr=prelim_ticket,
            vol_floor=self.cfg.vol_floor,
            apply_price_cap=False,
        )
        core_retention_isins = {
            s.isin for _, pct_rank, s in full_core_ranked if pct_rank <= self.cfg.core_retention_top_frac
        }
        core_score_by_isin = {s.isin: q for q, _, s in full_core_ranked}
        top_replacement_score = core_ranked[0].score if core_ranked else 0.0
        top_core_isins = {t.isin_or_pair for t in core_ranked}
        nse_feat_map = {s.isin: s for s in frame.nse_stocks}
        crp_feat_map = {a.pair: a for a in frame.crypto_assets}

        for lot in open_lots:
            key = lot["isin_or_pair"]
            lot_id = int(lot["lot_id"])
            sleeve: SleeveName = lot["sleeve"]
            asset_class = lot["asset_class"]
            qty = float(lot["qty_remaining"])
            active_stop = float(lot["active_stop_inr"])
            unit_cost = float(lot["unit_cost_inr"])
            holding_days = (today - date.fromisoformat(lot["buy_date"])).days

            cur_px = frame.sunday_prices_inr.get(key, unit_cost)
            intra_low = frame.intraperiod_lows_inr.get(key, cur_px)

            # A. Standing Broker Clock: Intraperiod GTT catastrophe/hard stop hit
            if intra_low <= active_stop:
                exit_orders.append(
                    ExitOrder(
                        lot_id=lot_id,
                        sleeve=sleeve,
                        asset_class=asset_class,
                        isin_or_pair=key,
                        symbol=lot["symbol"],
                        qty=qty,
                        trigger_price_inr=min(active_stop, cur_px),
                        reason="STANDING_GTT_STOP_HIT",
                        is_mandatory=True,
                    )
                )
                continue

            # B. Crypto Hard Macro Veto bypasses tax hurdle
            if asset_class == "CRYPTO_VDA" and "CRYPTO_MACRO_VETO" in crp_radar.override_flags:
                exit_orders.append(
                    ExitOrder(
                        lot_id=lot_id,
                        sleeve=sleeve,
                        asset_class=asset_class,
                        isin_or_pair=key,
                        symbol=lot["symbol"],
                        qty=qty,
                        trigger_price_inr=cur_px,
                        reason="CRYPTO_HARD_MACRO_VETO",
                        is_mandatory=True,
                    )
                )
                continue

            # C. Tactical 25-trading-day (~35 calendar day) Time Stop if stagnant
            if sleeve == "nse_tact" and holding_days >= 35 and key in nse_feat_map:
                atr20 = nse_feat_map[key].atr20_inr
                if cur_px < unit_cost + atr20:
                    exit_orders.append(
                        ExitOrder(
                            lot_id=lot_id,
                            sleeve=sleeve,
                            asset_class=asset_class,
                            isin_or_pair=key,
                            symbol=lot["symbol"],
                            qty=qty,
                            trigger_price_inr=cur_px,
                            reason="TACTICAL_TIME_STOP",
                            is_mandatory=True,
                        )
                    )
                    continue

            # D. Discretionary NSE Core Rank Exit (Top-35% retention + real score-delta hurdle)
            if sleeve == "nse_core" and key not in core_retention_isins and core_ranked:
                cur_q = core_score_by_isin.get(key, 0.0)
                stock_vol = (
                    max(nse_feat_map[key].vol_126d_ann, self.cfg.vol_floor)
                    if key in nse_feat_map
                    else self.cfg.vol_floor
                )
                # Q_core is annualized excess return / vol -> 6m expected edge (%) = delta_Q * vol * 50
                expected_6m_edge_pct = max(0.0, (top_replacement_score - cur_q) * stock_vol * 50.0)
                decision = evaluate_tax_hurdle(
                    RotationCandidate(
                        symbol=lot["symbol"],
                        asset_class="NSE_EQ",
                        holding_days=holding_days,
                        current_price_inr=cur_px,
                        unit_cost_inr=unit_cost,
                        position_value_inr=qty * cur_px,
                        expected_6m_edge_pct=expected_6m_edge_pct,
                        is_mandatory_exit=False,
                    ),
                    hurdle_buffer_pct=self.cfg.hurdle_buffer_pct,
                    nse_dp_sell_fee_inr=self.cfg.nse_dp_sell_fee_inr,
                )
                if decision.approved:
                    exit_orders.append(
                        ExitOrder(
                            lot_id=lot_id,
                            sleeve=sleeve,
                            asset_class="NSE_EQ",
                            isin_or_pair=key,
                            symbol=lot["symbol"],
                            qty=qty,
                            trigger_price_inr=cur_px,
                            reason=f"RANK_ROTATION:{decision.reason}",
                            is_mandatory=False,
                        )
                    )
                else:
                    blocked_rotations.append(f"{lot['symbol']}:{decision.reason}")

        # 3. Build current PortfolioView for Stage 2 v2.0 Router
        sleeve_vals: dict[SleeveName, float] = {
            "nse_core": 0.0,
            "nse_tact": 0.0,
            "crypto_core": 0.0,
            "yield_reserve": (
                ledger.get_bucket_balance("RAIL_LIQUIDCASE") + ledger.get_bucket_balance("RAIL_BANK_FD")
            ),
        }
        exiting_lot_ids = {e.lot_id for e in exit_orders}
        for lot in open_lots:
            if int(lot["lot_id"]) in exiting_lot_ids:
                continue
            s_name: SleeveName = lot["sleeve"]
            px = frame.sunday_prices_inr.get(lot["isin_or_pair"], float(lot["unit_cost_inr"]))
            sleeve_vals[s_name] += float(lot["qty_remaining"]) * px

        portfolio = PortfolioView(
            as_of_date=frame.week_end_date,
            sleeve_values_inr=sleeve_vals,
            cash_dust_inr=ledger.get_bucket_balance("CASH_DUST"),
            windfall_queue_inr=ledger.get_bucket_balance("WINDFALL_QUEUE"),
            reserve_rails_inr={
                "liquid_etf": ledger.get_bucket_balance("RAIL_LIQUIDCASE"),
                "fast_bank": ledger.get_bucket_balance("RAIL_BANK_FD"),
            },
            tactical_recent_payoff_mult=self._tactical_payoff_mult(ledger),
        )

        # 4. Score fresh candidates across sleeves
        tact_tickets = score_nse_tactical_candidates(
            frame.nse_stocks,
            nse_radar=nse_radar,
            quarantined_isins=frame.quarantined_isins,
            active_ticket_inr=prelim_ticket,
            vcp_ratio_max=self.cfg.vcp_ratio_max,
            max_ext_atr=self.cfg.max_ext_atr,
            min_viable_ticket_inr=self.cfg.min_ticket_inr,
        )
        crp_tickets = score_crypto_candidates(
            frame.crypto_assets,
            crp_radar=crp_radar,
            usdinr=frame.usdinr,
        )
        all_tickets = core_ranked + tact_tickets + crp_tickets

        # 5. Run Stage 2 v2.0 Dynamic Inflow Router + 25/35/40 Tranche FSM
        payday_cash = frame.inflow_inr if frame.is_payday else 0.0
        plan, next_nse_ts, next_crp_ts = self.router.route_with_tranches(
            portfolio=portfolio,
            inflow_inr=payday_cash,
            nse_radar=nse_radar,
            crp_radar=crp_radar,
            tickets=all_tickets,
            event_id=f"week_{frame.week_end_date}",
            nse_tranche_state=nse_tranche,
            crp_tranche_state=crp_tranche,
            nse_price_ctx=MarketPriceContext(
                prev_regime_state=nse_mem.prev_state,
                week_close=frame.nifty500_close,
                week_low=frame.nifty500_week_low,
                week_high=frame.nifty500_week_high,
            ),
            crp_price_ctx=MarketPriceContext(
                prev_regime_state=crp_mem.prev_state,
                week_close=frame.crp_radar_in.btc_close,
                week_low=frame.btc_week_low_usd,
                week_high=frame.btc_week_high_usd,
            ),
            blocked_rotations=tuple(blocked_rotations),
        )

        # Update weekly trailing stops for surviving open lots (pure calculation ready for persistence)
        self._refresh_trailing_stops(ledger, open_lots, exiting_lot_ids, frame, nse_feat_map, crp_feat_map)

        return WeeklyEvaluation(
            week_end_date=frame.week_end_date,
            nse_radar=nse_radar,
            crp_radar=crp_radar,
            next_nse_mem=next_nse_mem,
            next_crp_mem=next_crp_mem,
            next_nse_tranche=next_nse_ts,
            next_crp_tranche=next_crp_ts,
            exit_orders=exit_orders,
            routing_plan=plan,
            selected_tickets={
                "nse_core": core_ranked[:3],
                "nse_tact": tact_tickets[:2],
                "crypto_core": crp_tickets[:2],
                "yield_reserve": [],
            },
            blocked_rotations=tuple(blocked_rotations),
        )

    def _tactical_payoff_mult(self, ledger: SQLiteTaxLedger) -> float:
        rows = ledger.conn.execute(
            """
            SELECT e.realized_pnl_inr FROM realized_tax_events e
            JOIN tax_lots_fifo l ON e.lot_id = l.lot_id
            WHERE l.sleeve = 'nse_tact'
            ORDER BY e.event_id DESC LIMIT 8
            """
        ).fetchall()
        if len(rows) < 4:
            return 1.0
        wins = [float(r["realized_pnl_inr"]) for r in rows if float(r["realized_pnl_inr"]) > 0]
        losses = [abs(float(r["realized_pnl_inr"])) for r in rows if float(r["realized_pnl_inr"]) <= 0]
        if not losses:
            return 1.25
        payoff_ratio = sum(wins) / sum(losses)
        return max(0.50, min(1.25, 0.50 + 0.35 * payoff_ratio))

    def _refresh_trailing_stops(
        self,
        ledger: SQLiteTaxLedger,
        open_lots: list,
        exiting_lot_ids: set[int],
        frame: WeeklyMarketFrame,
        nse_feat_map: dict[str, NseStockFeatures],
        crp_feat_map: dict[str, CryptoAssetFeatures],
    ) -> None:
        """Ratchet Chandelier trailing stops upward only (never loosen a stop)."""
        with ledger.conn:
            for lot in open_lots:
                lot_id = int(lot["lot_id"])
                if lot_id in exiting_lot_ids:
                    continue
                key = lot["isin_or_pair"]
                cur_px = frame.sunday_prices_inr.get(key)
                if cur_px is None:
                    continue

                new_peak = max(float(lot["peak_price_inr"]), cur_px)
                cur_stop = float(lot["active_stop_inr"])
                unit_cost = float(lot["unit_cost_inr"])

                if lot["sleeve"] == "nse_core" and key in nse_feat_map:
                    atr = nse_feat_map[key].atr20_inr
                    cat_pct = 0.88 if int(lot["is_tranche1_probe"]) == 1 else 0.80
                    cand_stop = max(new_peak - (1.5 * self.cfg.base_atr_mult) * atr, new_peak * cat_pct)
                elif lot["sleeve"] == "nse_tact" and key in nse_feat_map:
                    atr = nse_feat_map[key].atr20_inr
                    cand_stop = new_peak - self.cfg.base_atr_mult * atr
                    # Breakeven ratchet once unrealized gain >= 2*ATR
                    if new_peak >= unit_cost + self.cfg.base_atr_mult * atr:
                        cand_stop = max(cand_stop, unit_cost)
                elif lot["sleeve"] == "crypto_core" and key in crp_feat_map:
                    atr_inr = crp_feat_map[key].atr20_usd * frame.usdinr
                    cand_stop = max(new_peak - (1.75 * self.cfg.base_atr_mult) * atr_inr, new_peak * 0.75)
                else:
                    continue

                final_stop = round(max(cur_stop, cand_stop), 4)
                ledger.conn.execute(
                    "UPDATE tax_lots_fifo SET peak_price_inr = ?, active_stop_inr = ? WHERE lot_id = ?",
                    (new_peak, final_stop, lot_id),
                )


def compute_xirr(cashflows: list[tuple[date, float]]) -> float:
    """Pure-Python bisection XIRR solver for irregular/monthly dated cash flows."""
    if len(cashflows) < 2:
        return 0.0
    d0 = cashflows[0][0]

    def npv(rate: float) -> float:
        return sum(cf / ((1.0 + rate) ** ((d - d0).days / 365.0)) for d, cf in cashflows)

    lo, hi = -0.95, 5.0
    f_lo, f_hi = npv(lo), npv(hi)
    if f_lo * f_hi > 0:
        return 0.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        f_mid = npv(mid)
        if abs(f_mid) < 1e-7:
            return mid
        if f_lo * f_mid <= 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class BacktestReport:
    start_date: str
    end_date: str
    total_contributed_inr: float
    hybrid_final_nav_inr: float
    shadow_sip_final_nav_inr: float
    total_est_tax_inr: float
    hybrid_post_tax_xirr_pct: float
    shadow_sip_xirr_pct: float
    net_alpha_xirr_pct: float
    max_drawdown_pct: float
    conservation_ok: bool
    skipped_gap_orders: int


class BacktestSimulator:
    """Event-driven simulator executing DeskOrchestrator against SQLiteTaxLedger."""

    def __init__(
        self,
        db_path: str | Path,
        cfg: StrategyConfig | None = None,
        shadow_nse_weight: float = 0.80,
    ) -> None:
        self.cfg = cfg or StrategyConfig()
        self.orchestrator = DeskOrchestrator(self.cfg)
        self.ledger = SQLiteTaxLedger(db_path)
        self.shadow_nse_weight = shadow_nse_weight

    def run(self, frames: list[WeeklyMarketFrame]) -> BacktestReport:
        nse_mem = RadarMemory(prev_state="EXPANSION")
        crp_mem = RadarMemory(prev_state="EXPANSION")
        nse_ts = TrancheMachineState(market="NSE")
        crp_ts = TrancheMachineState(market="CRYPTO")

        cashflows_hybrid: list[tuple[date, float]] = []
        cashflows_shadow: list[tuple[date, float]] = []
        shadow_nifty_units = 0.0
        shadow_btc_units = 0.0
        peak_nav = 0.0
        max_dd = 0.0
        total_contributed = 0.0
        skipped_gaps = 0

        for idx, frame in enumerate(frames):
            exec_date = frame.monday_date or frame.week_end_date
            ev = self.orchestrator.evaluate_week(frame, self.ledger, nse_mem, crp_mem, nse_ts, crp_ts)
            nse_mem, crp_mem = ev.next_nse_mem, ev.next_crp_mem
            nse_ts, crp_ts = ev.next_nse_tranche, ev.next_crp_tranche

            # 1. Execute Exit Orders -> Credit net proceeds to Dual-Rail Reserve
            for ex in ev.exit_orders:
                fill_px = frame.monday_open_inr.get(ex.isin_or_pair, ex.trigger_price_inr)
                if ex.reason == "STANDING_GTT_STOP_HIT":
                    fill_px = min(ex.trigger_price_inr, fill_px)
                gross = ex.qty * fill_px
                if ex.asset_class == "NSE_EQ":
                    charges = round(gross * self.cfg.nse_slippage_rate + self.cfg.nse_dp_sell_fee_inr, 2)
                    tds = 0.0
                    rail = "RAIL_LIQUIDCASE"
                else:
                    charges = round(gross * self.cfg.crypto_spread_rate, 2)
                    tds = round(gross * self.cfg.crypto_tds_rate, 2)
                    rail = "RAIL_BANK_FD"

                self.ledger.record_fill(
                    FillEvent(
                        event_id=f"sell_{frame.week_end_date}_{ex.lot_id}",
                        fill_date=exec_date,
                        sleeve=ex.sleeve,
                        asset_class=ex.asset_class,
                        isin_or_pair=ex.isin_or_pair,
                        symbol=ex.symbol,
                        side="SELL",
                        qty=ex.qty,
                        price_inr=fill_px,
                        direct_charges_inr=charges,
                        tds_deducted_inr=tds,
                    )
                )
                net_proceeds = round(gross - charges, 2)
                self.ledger.record_cash_movement(
                    f"proceeds_{frame.week_end_date}_{ex.lot_id}", exec_date, rail, net_proceeds, ex.reason
                )

            # 2. Process Payday Inflow + Windfall Queue + Cash Dust
            if frame.is_payday and frame.inflow_inr > 0:
                total_contributed += frame.inflow_inr
                dt = date.fromisoformat(exec_date)
                cashflows_hybrid.append((dt, -frame.inflow_inr))
                cashflows_shadow.append((dt, -frame.inflow_inr))

                self.ledger.record_cash_movement(
                    f"inflow_{frame.week_end_date}", exec_date, "EXTERNAL_INFLOW", frame.inflow_inr, "PAYDAY"
                )
                # Shadow passive SIP buys Nifty 500 + BTC immediately with identical inflow
                btc_inr = frame.crp_radar_in.btc_close * frame.usdinr
                shadow_nifty_units += (frame.inflow_inr * self.shadow_nse_weight) / max(frame.nifty500_close, 1.0)
                shadow_btc_units += (frame.inflow_inr * (1.0 - self.shadow_nse_weight)) / max(btc_inr, 1.0)

            # Reconcile windfall queue delta
            cur_wf = self.ledger.get_bucket_balance("WINDFALL_QUEUE")
            wf_delta = round(ev.routing_plan.next_windfall_queue_inr - cur_wf, 2)
            if abs(wf_delta) > 1e-6:
                self.ledger.record_cash_movement(
                    f"wf_{frame.week_end_date}", exec_date, "WINDFALL_QUEUE", wf_delta, "WINDFALL_SYNC"
                )

            # Consume prior cash dust into this week's deployable pool if payday
            prev_dust = self.ledger.get_bucket_balance("CASH_DUST")
            if frame.is_payday and prev_dust > 0:
                self.ledger.record_cash_movement(
                    f"dust_draw_{frame.week_end_date}", exec_date, "CASH_DUST", -prev_dust, "DUST_CARRY"
                )

            # 3. Execute Sleeve Allocations (Respecting Monday Limit Cap & Integer Shares)
            new_dust_acc = 0.0
            res_delta = ev.routing_plan.allocations_inr["yield_reserve"]
            if res_delta > 0:
                split = allocate_reserve_rails(
                    res_delta,
                    self.ledger.get_bucket_balance("RAIL_LIQUIDCASE"),
                    self.ledger.get_bucket_balance("RAIL_BANK_FD"),
                )
                if split["liquid_etf"] > 0:
                    self.ledger.record_cash_movement(
                        f"res_etf_{frame.week_end_date}", exec_date, "RAIL_LIQUIDCASE", split["liquid_etf"]
                    )
                if split["fast_bank"] > 0:
                    self.ledger.record_cash_movement(
                        f"res_bank_{frame.week_end_date}", exec_date, "RAIL_BANK_FD", split["fast_bank"]
                    )
            elif res_delta < 0:
                # Tranche withdrawal from reserve rails
                need = abs(res_delta)
                etf_avail = self.ledger.get_bucket_balance("RAIL_LIQUIDCASE")
                from_etf = min(etf_avail, need)
                if from_etf > 0:
                    self.ledger.record_cash_movement(
                        f"tr_etf_{frame.week_end_date}", exec_date, "RAIL_LIQUIDCASE", -from_etf, "TRANCHE_DRAW"
                    )
                rem = round(need - from_etf, 2)
                if rem > 0:
                    self.ledger.record_cash_movement(
                        f"tr_bank_{frame.week_end_date}", exec_date, "RAIL_BANK_FD", -rem, "TRANCHE_DRAW"
                    )

            is_probe = any("FIRE_T1_PROBE" in a for a in ev.routing_plan.tranche_actions)
            for sleeve in ("nse_core", "nse_tact", "crypto_core"):
                budget = ev.routing_plan.allocations_inr[sleeve]
                if budget <= 0:
                    continue
                candidates = ev.selected_tickets[sleeve]
                filled = False
                for cand in candidates:
                    mon_px = frame.monday_open_inr.get(cand.isin_or_pair, cand.ref_price_inr)
                    # Stage 2 v2.0 Guard: Hard Monday Limit Ceiling (blocks 15% gap-up chasing)
                    if mon_px > cand.max_entry_price_inr:
                        skipped_gaps += 1
                        continue

                    if sleeve in ("nse_core", "nse_tact"):
                        eff_px = mon_px * (1.0 + self.cfg.nse_slippage_rate)
                        qty = math.floor(budget / eff_px)
                        
                        if qty <= 0:
                            continue
                        charges = round(qty * mon_px * self.cfg.nse_slippage_rate, 2)
                        spent = round(qty * mon_px + charges, 2)
                        if spent > budget:
                            qty -= 1
                            if qty <= 0:
                                continue
                            charges = round(qty * mon_px * self.cfg.nse_slippage_rate, 2)
                            spent = round(qty * mon_px + charges, 2)
                        stop = round(mon_px * 0.88, 2) if is_probe else cand.initial_stop_inr
                        self.ledger.record_fill(
                            FillEvent(
                                event_id=f"buy_{frame.week_end_date}_{sleeve}_{cand.symbol}",
                                fill_date=exec_date,
                                sleeve=sleeve,
                                asset_class="NSE_EQ",
                                isin_or_pair=cand.isin_or_pair,
                                symbol=cand.symbol,
                                side="BUY",
                                qty=float(qty),
                                price_inr=mon_px,
                                direct_charges_inr=charges,
                                is_tranche1_probe=is_probe,
                            ),
                            initial_stop_inr=stop,
                        )
                        new_dust_acc += round(budget - spent, 2)
                        filled = True
                        break
                    else:
                        charges = round(budget * self.cfg.crypto_spread_rate, 2)
                        net_buy = budget - charges
                        qty = net_buy / mon_px
                        self.ledger.record_fill(
                            FillEvent(
                                event_id=f"buy_{frame.week_end_date}_{sleeve}_{cand.symbol}",
                                fill_date=exec_date,
                                sleeve="crypto_core",
                                asset_class="CRYPTO_VDA",
                                isin_or_pair=cand.isin_or_pair,
                                symbol=cand.symbol,
                                side="BUY",
                                qty=qty,
                                price_inr=mon_px,
                                direct_charges_inr=charges,
                                fx_usdinr=frame.usdinr,
                                is_tranche1_probe=is_probe,
                            ),
                            initial_stop_inr=cand.initial_stop_inr,
                        )
                        filled = True
                        break

                if not filled:
                    # Unfilled budget rolls cleanly into cash_dust for next payday
                    new_dust_acc += budget

            if new_dust_acc > 1e-6:
                self.ledger.record_cash_movement(
                    f"dust_add_{frame.week_end_date}", exec_date, "CASH_DUST", round(new_dust_acc, 2), "INTEGER_DUST"
                )

            # 4. Mark-to-Market Equity Curve & Drawdown Tracking
            nav = self._mark_to_market_nav(frame.sunday_prices_inr)
            peak_nav = max(peak_nav, nav)
            if peak_nav > 0:
                dd = ((peak_nav - nav) / peak_nav) * 100.0
                max_dd = max(max_dd, dd)

            # Persist weekly regime & shadow benchmark rows
            btc_inr = frame.crp_radar_in.btc_close * frame.usdinr
            shadow_nav = shadow_nifty_units * frame.nifty500_close + shadow_btc_units * btc_inr
            alpha_bps = ((nav - shadow_nav) / shadow_nav * 10_000.0) if shadow_nav > 0 else 0.0
            with self.ledger.conn:
                self.ledger.conn.execute(
                    """
                    INSERT OR REPLACE INTO shadow_benchmark_ledger
                    (trade_date, inflow_inr, nifty500_units, btc_units, shadow_nav_inr, hybrid_nav_inr, net_alpha_bps)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        frame.week_end_date,
                        frame.inflow_inr if frame.is_payday else 0.0,
                        shadow_nifty_units,
                        shadow_btc_units,
                        shadow_nav,
                        nav,
                        alpha_bps,
                    ),
                )

        # 5. Final Post-Tax XIRR & Conservation Check
        last_dt = date.fromisoformat(frames[-1].week_end_date)
        final_nav = self._mark_to_market_nav(frames[-1].sunday_prices_inr)
        last_btc_inr = frames[-1].crp_radar_in.btc_close * frames[-1].usdinr
        final_shadow = shadow_nifty_units * frames[-1].nifty500_close + shadow_btc_units * last_btc_inr

        tax_row = self.ledger.conn.execute(
            "SELECT COALESCE(SUM(total_est_tax_inr), 0.0) AS t FROM fy_tax_summary"
        ).fetchone()
        total_tax = float(tax_row["t"])

        cashflows_hybrid.append((last_dt, max(0.0, final_nav - total_tax)))
        cashflows_shadow.append((last_dt, final_shadow))

        h_xirr = compute_xirr(cashflows_hybrid) * 100.0
        s_xirr = compute_xirr(cashflows_shadow) * 100.0

        return BacktestReport(
            start_date=frames[0].week_end_date,
            end_date=frames[-1].week_end_date,
            total_contributed_inr=round(total_contributed, 2),
            hybrid_final_nav_inr=round(final_nav - total_tax, 2),
            shadow_sip_final_nav_inr=round(final_shadow, 2),
            total_est_tax_inr=round(total_tax, 2),
            hybrid_post_tax_xirr_pct=round(h_xirr, 2),
            shadow_sip_xirr_pct=round(s_xirr, 2),
            net_alpha_xirr_pct=round(h_xirr - s_xirr, 2),
            max_drawdown_pct=round(max_dd, 2),
            conservation_ok=self.ledger.verify_conservation_invariant(),
            skipped_gap_orders=skipped_gaps,
        )

    def _mark_to_market_nav(self, prices_inr: dict[str, float]) -> float:
        cash = sum(
            self.ledger.get_bucket_balance(b)
            for b in ("CASH_DUST", "WINDFALL_QUEUE", "RAIL_LIQUIDCASE", "RAIL_BANK_FD")
        )
        lots = self.ledger.conn.execute(
            "SELECT isin_or_pair, qty_remaining, unit_cost_inr FROM tax_lots_fifo WHERE status = 'OPEN'"
        ).fetchall()
        holdings = sum(float(r["qty_remaining"]) * prices_inr.get(r["isin_or_pair"], float(r["unit_cost_inr"])) for r in lots)
        return round(cash + holdings, 2)