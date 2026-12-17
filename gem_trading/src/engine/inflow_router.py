from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal

from src.contracts import (
    InflowRouter,
    PortfolioView,
    RadarSnapshot,
    RegimeState,
    RoutingPlan,
    SignalTicket,
    SleeveName,
)

BASE_WEIGHTS: dict[SleeveName, float] = {
    "nse_core": 0.45,
    "nse_tact": 0.20,
    "crypto_core": 0.20,
    "yield_reserve": 0.15,
}
TIE_BREAK_ORDER: tuple[SleeveName, ...] = ("nse_core", "crypto_core", "yield_reserve", "nse_tact")


@dataclass(frozen=True)
class TrancheMachineState:
    market: Literal["NSE", "CRYPTO"]
    campaign_status: Literal["IDLE", "T1_ACTIVE", "T2_ACTIVE", "COOLDOWN"] = "IDLE"
    tranche1_date: str | None = None
    tranche1_ref_low: float | None = None
    tranche2_date: str | None = None
    aborted_date: str | None = None
    aborted_index_high: float | None = None


@dataclass(frozen=True)
class MarketPriceContext:
    prev_regime_state: RegimeState
    week_close: float
    week_low: float
    week_high: float


@dataclass(frozen=True)
class TrancheDecision:
    next_state: TrancheMachineState
    deploy_inr: float
    target_sleeve: SleeveName | None
    is_tranche1_probe: bool
    action_log: str | None


def step_tranche_fsm(
    state: TrancheMachineState,
    radar: RadarSnapshot,
    price_ctx: MarketPriceContext,
    as_of_date: str,
    available_market_excess_inr: float,
    min_ticket_inr: float = 5000.0,
    cooldown_days: int = 56,
    tranche_gap_days: int = 28,
) -> TrancheDecision:
    """
    Pure Stage 2 v2.0 25% / 35% / 40% recovery tranche state machine with
    dead-cat abort switch and 8-week post-abort double-dip cooldown.
    """
    today = date.fromisoformat(as_of_date)
    core_sleeve: SleeveName = "nse_core" if state.market == "NSE" else "crypto_core"

    # 1. Handle COOLDOWN exit conditions
    working = state
    if working.campaign_status == "COOLDOWN":
        days_since_abort = (today - date.fromisoformat(working.aborted_date)).days if working.aborted_date else cooldown_days
        broke_prior_high = (
            working.aborted_index_high is not None and price_ctx.week_close > working.aborted_index_high
        )
        if days_since_abort >= cooldown_days or broke_prior_high:
            working = TrancheMachineState(market=state.market, campaign_status="IDLE")
        else:
            return TrancheDecision(
                next_state=working,
                deploy_inr=0.0,
                target_sleeve=None,
                is_tranche1_probe=False,
                action_log=f"{state.market}:COOLDOWN_BLOCKED({days_since_abort}d/{cooldown_days}d)",
            )

    # 2. Active T1 or T2 -> Dead-Cat Abort if market reverts to STRESS
    if working.campaign_status in ("T1_ACTIVE", "T2_ACTIVE") and radar.state == "STRESS":
        aborted = TrancheMachineState(
            market=state.market,
            campaign_status="COOLDOWN",
            aborted_date=as_of_date,
            aborted_index_high=price_ctx.week_high,
        )
        return TrancheDecision(
            next_state=aborted,
            deploy_inr=0.0,
            target_sleeve=None,
            is_tranche1_probe=False,
            action_log=f"{state.market}:DEAD_CAT_ABORT->COOLDOWN(high={price_ctx.week_high:.2f})",
        )

    # 3. IDLE -> Tranche 1 (25% probe) on STRESS -> EXPANSION transition
    if working.campaign_status == "IDLE":
        just_upgraded = price_ctx.prev_regime_state == "STRESS" and radar.state == "EXPANSION"
        if just_upgraded and available_market_excess_inr >= min_ticket_inr:
            raw_t1 = 0.25 * available_market_excess_inr
            deploy = min(available_market_excess_inr, max(min_ticket_inr, round(raw_t1, 2)))
            nxt = TrancheMachineState(
                market=state.market,
                campaign_status="T1_ACTIVE",
                tranche1_date=as_of_date,
                tranche1_ref_low=price_ctx.week_low,
            )
            return TrancheDecision(
                next_state=nxt,
                deploy_inr=deploy,
                target_sleeve=core_sleeve,
                is_tranche1_probe=True,
                action_log=f"{state.market}:FIRE_T1_PROBE(₹{deploy:.0f}->{core_sleeve})",
            )
        return TrancheDecision(working, 0.0, None, False, None)

    # 4. T1_ACTIVE -> Tranche 2 (35/75 of remaining excess) after 4 weeks holding above T1 low
    if working.campaign_status == "T1_ACTIVE":
        days_since_t1 = (today - date.fromisoformat(working.tranche1_date)).days if working.tranche1_date else 0
        held_low = working.tranche1_ref_low is None or price_ctx.week_close >= working.tranche1_ref_low
        if radar.state == "EXPANSION" and days_since_t1 >= tranche_gap_days and held_low:
            if available_market_excess_inr >= min_ticket_inr:
                raw_t2 = (0.35 / 0.75) * available_market_excess_inr
                deploy = min(available_market_excess_inr, max(min_ticket_inr, round(raw_t2, 2)))
                nxt = TrancheMachineState(
                    market=state.market,
                    campaign_status="T2_ACTIVE",
                    tranche1_date=working.tranche1_date,
                    tranche1_ref_low=working.tranche1_ref_low,
                    tranche2_date=as_of_date,
                )
                return TrancheDecision(
                    next_state=nxt,
                    deploy_inr=deploy,
                    target_sleeve=core_sleeve,
                    is_tranche1_probe=False,
                    action_log=f"{state.market}:FIRE_T2_CONFIRM(₹{deploy:.0f}->{core_sleeve})",
                )
            return TrancheDecision(
                TrancheMachineState(market=state.market, campaign_status="IDLE"),
                0.0,
                None,
                False,
                f"{state.market}:CAMPAIGN_COMPLETE_LOW_EXCESS",
            )
        return TrancheDecision(working, 0.0, None, False, None)

    # 5. T2_ACTIVE -> Tranche 3 (remaining 100% of market excess down to baseline) after 4 weeks
    if working.campaign_status == "T2_ACTIVE":
        days_since_t2 = (today - date.fromisoformat(working.tranche2_date)).days if working.tranche2_date else 0
        if radar.state == "EXPANSION" and days_since_t2 >= tranche_gap_days:
            deploy = round(available_market_excess_inr, 2) if available_market_excess_inr >= min_ticket_inr else 0.0
            nxt = TrancheMachineState(market=state.market, campaign_status="IDLE")
            log = (
                f"{state.market}:FIRE_T3_FINAL(₹{deploy:.0f})"
                if deploy > 0
                else f"{state.market}:CAMPAIGN_COMPLETE"
            )
            return TrancheDecision(nxt, deploy, core_sleeve if deploy > 0 else None, False, log)

    return TrancheDecision(working, 0.0, None, False, None)


class AdaptiveInflowRouter(InflowRouter):
    """Stage 2 v2.0 Dynamic Inflow Router with Windfall Staging, Dust Carryover & Dual-Rail Reserve."""

    def __init__(
        self,
        base_monthly_inflow_inr: float = 5000.0,
        min_ticket_inr: float = 5000.0,
        chop_reserve_ceiling: float = 0.35,
        reserve_baseline: float = 0.15,
        reserve_hard_floor: float = 0.05,
    ) -> None:
        self.base_monthly_inflow_inr = base_monthly_inflow_inr
        self.min_ticket_inr = min_ticket_inr
        self.chop_reserve_ceiling = chop_reserve_ceiling
        self.reserve_baseline = reserve_baseline
        self.reserve_hard_floor = reserve_hard_floor

    def route(
        self,
        portfolio: PortfolioView,
        inflow_inr: float,
        nse_radar: RadarSnapshot,
        crp_radar: RadarSnapshot,
        tickets: list[SignalTicket],
        event_id: str | None = None,
        nse_tranche_state: TrancheMachineState | None = None,
        crp_tranche_state: TrancheMachineState | None = None,
        nse_price_ctx: MarketPriceContext | None = None,
        crp_price_ctx: MarketPriceContext | None = None,
        blocked_rotations: tuple[str, ...] = (),
    ) -> RoutingPlan:
        """Compute deterministic RoutingPlan + reserve tranche deployments."""
        plan, _, _ = self.route_with_tranches(
            portfolio=portfolio,
            inflow_inr=inflow_inr,
            nse_radar=nse_radar,
            crp_radar=crp_radar,
            tickets=tickets,
            event_id=event_id or f"route_{portfolio.as_of_date}",
            nse_tranche_state=nse_tranche_state or TrancheMachineState(market="NSE"),
            crp_tranche_state=crp_tranche_state or TrancheMachineState(market="CRYPTO"),
            nse_price_ctx=nse_price_ctx,
            crp_price_ctx=crp_price_ctx,
            blocked_rotations=blocked_rotations,
        )
        return plan

    def route_with_tranches(
        self,
        portfolio: PortfolioView,
        inflow_inr: float,
        nse_radar: RadarSnapshot,
        crp_radar: RadarSnapshot,
        tickets: list[SignalTicket],
        event_id: str,
        nse_tranche_state: TrancheMachineState,
        crp_tranche_state: TrancheMachineState,
        nse_price_ctx: MarketPriceContext | None = None,
        crp_price_ctx: MarketPriceContext | None = None,
        blocked_rotations: tuple[str, ...] = (),
    ) -> tuple[RoutingPlan, TrancheMachineState, TrancheMachineState]:
        V_current = sum(portfolio.sleeve_values_inr.values())
        next_windfall = portfolio.windfall_queue_inr
        allocations: dict[SleeveName, float] = {
            "nse_core": 0.0,
            "nse_tact": 0.0,
            "crypto_core": 0.0,
            "yield_reserve": 0.0,
        }

        if inflow_inr > 0.0:
            # 1. Velocity Cap & Windfall Staging Queue (Payday only)
            c_cap = max(2.0 * self.base_monthly_inflow_inr, 0.12 * V_current)
            if inflow_inr > c_cap:
                deploy_inflow = c_cap
                next_windfall += inflow_inr - c_cap
            else:
                room = max(0.0, c_cap - inflow_inr)
                stream_out = min(next_windfall, self.base_monthly_inflow_inr, room)
                deploy_inflow = inflow_inr + stream_out
                next_windfall -= stream_out

            # Add unspent integer-share cash dust from prior period (Payday only)
            effective_ticket = round(deploy_inflow + portfolio.cash_dust_inr, 2)
            next_cash_dust = 0.0
            V_tot_new = V_current + effective_ticket

            # 2. Regime-Adjusted Effective Targets
            in_stress = (nse_radar.state == "STRESS") or (crp_radar.state == "STRESS")
            has_tact_signal = any(t.sleeve == "nse_tact" for t in tickets)

            w_eff: dict[SleeveName, float] = {
                "nse_core": BASE_WEIGHTS["nse_core"] * nse_radar.multiplier,
                "nse_tact": BASE_WEIGHTS["nse_tact"] if (nse_radar.state == "EXPANSION" and has_tact_signal) else 0.0,
                "crypto_core": BASE_WEIGHTS["crypto_core"] * crp_radar.multiplier,
                "yield_reserve": 0.0,
            }
            raw_res_w = max(self.reserve_hard_floor, 1.0 - (w_eff["nse_core"] + w_eff["nse_tact"] + w_eff["crypto_core"]))
            w_eff["yield_reserve"] = raw_res_w if in_stress else min(self.chop_reserve_ceiling, raw_res_w)

            # 3. Deficit Priority Scores (E_core = E_crp = E_res = 1.0; only Tactical adaptive)
            e_tact = max(0.50, min(1.25, portfolio.tactical_recent_payoff_mult))
            expectancy: dict[SleeveName, float] = {
                "nse_core": 1.0,
                "nse_tact": e_tact,
                "crypto_core": 1.0,
                "yield_reserve": 1.0,
            }
            P: dict[SleeveName, float] = {
                k: max(0.0, w_eff[k] * V_tot_new - portfolio.sleeve_values_inr[k]) * expectancy[k]
                for k in BASE_WEIGHTS
            }

            # 4. Mode A (Greedy Single-Ticket) vs Mode B (Proportional Multi-Ticket)
            if effective_ticket < 2.0 * self.min_ticket_inr:
                mode: Literal["GREEDY", "PROPORTIONAL"] = "GREEDY"
                winner = self._pick_greedy_winner(P, w_eff, portfolio.sleeve_values_inr, V_tot_new, in_stress, nse_radar.state)
                allocations[winner] = effective_ticket
            else:
                mode = "PROPORTIONAL"
                total_P = sum(P.values())
                raw_alloc = {k: effective_ticket * (P[k] / total_P) for k in P if total_P > 0 and P[k] > 0}
                valid = {k: v for k, v in raw_alloc.items() if v >= self.min_ticket_inr}
                if not valid:
                    mode = "GREEDY"
                    winner = self._pick_greedy_winner(P, w_eff, portfolio.sleeve_values_inr, V_tot_new, in_stress, nse_radar.state)
                    allocations[winner] = effective_ticket
                else:
                    scale = effective_ticket / sum(valid.values())
                    assigned = 0.0
                    keys = list(valid.keys())
                    for k in keys[:-1]:
                        amt = round(valid[k] * scale, 2)
                        allocations[k] = amt
                        assigned += amt
                    allocations[keys[-1]] = round(effective_ticket - assigned, 2)
        else:
            # Non-payday Sunday: preserve cash_dust & windfall_queue; only evaluate recovery tranches below
            mode = "GREEDY"
            next_cash_dust = portfolio.cash_dust_inr
            V_tot_new = V_current

        # 5. Evaluate Stateful 25/35/40 Recovery Tranches (Ring-fenced 75% NSE / 25% Crypto)
        tranche_logs: list[str] = []
        next_nse_ts = nse_tranche_state
        next_crp_ts = crp_tranche_state

        # Windfall queue merges into Excess Reserve when a crash recovery fires
        reserve_pool = portfolio.sleeve_values_inr["yield_reserve"] + allocations["yield_reserve"] + next_windfall
        baseline_floor_inr = max(self.reserve_baseline, self.reserve_hard_floor) * (V_tot_new + next_windfall)
        hard_floor_inr = self.reserve_hard_floor * (V_tot_new + next_windfall)
        total_excess = max(0.0, min(reserve_pool - baseline_floor_inr, reserve_pool - hard_floor_inr))

        nse_excess_cap = round(total_excess * 0.75, 2)
        crp_excess_cap = round(
            max(self.min_ticket_inr, total_excess * 0.25) if total_excess >= 2.0 * self.min_ticket_inr else total_excess * 0.25,
            2,
        )

        tranche_drawn_total = 0.0
        if nse_price_ctx is not None:
            td_nse = step_tranche_fsm(
                state=nse_tranche_state,
                radar=nse_radar,
                price_ctx=nse_price_ctx,
                as_of_date=portfolio.as_of_date,
                available_market_excess_inr=nse_excess_cap,
                min_ticket_inr=self.min_ticket_inr,
            )
            next_nse_ts = td_nse.next_state
            if td_nse.action_log:
                tranche_logs.append(td_nse.action_log)
            if td_nse.deploy_inr > 0 and td_nse.target_sleeve is not None:
                allocations[td_nse.target_sleeve] = round(allocations[td_nse.target_sleeve] + td_nse.deploy_inr, 2)
                tranche_drawn_total += td_nse.deploy_inr

        if crp_price_ctx is not None:
            remaining_after_nse = max(0.0, total_excess - tranche_drawn_total)
            td_crp = step_tranche_fsm(
                state=crp_tranche_state,
                radar=crp_radar,
                price_ctx=crp_price_ctx,
                as_of_date=portfolio.as_of_date,
                available_market_excess_inr=min(crp_excess_cap, remaining_after_nse),
                min_ticket_inr=self.min_ticket_inr,
            )
            next_crp_ts = td_crp.next_state
            if td_crp.action_log:
                tranche_logs.append(td_crp.action_log)
            if td_crp.deploy_inr > 0 and td_crp.target_sleeve is not None:
                allocations[td_crp.target_sleeve] = round(allocations[td_crp.target_sleeve] + td_crp.deploy_inr, 2)
                tranche_drawn_total += td_crp.deploy_inr

        # Deduct tranche draws first from windfall queue (accelerated recovery), then from reserve
        if tranche_drawn_total > 0:
            from_windfall = min(next_windfall, tranche_drawn_total)
            next_windfall = round(next_windfall - from_windfall, 2)
            from_reserve = round(tranche_drawn_total - from_windfall, 2)
            allocations["yield_reserve"] = round(allocations["yield_reserve"] - from_reserve, 2)

        plan = RoutingPlan(
            plan_version="2.0",
            event_id=event_id,
            as_of_date=portfolio.as_of_date,
            mode=mode,
            allocations_inr=allocations,
            next_cash_dust_inr=round(next_cash_dust, 2),  # Updated by fill logger after integer-share execution
            next_windfall_queue_inr=round(next_windfall, 2),
            tranche_actions=tuple(tranche_logs),
            blocked_rotations=blocked_rotations,
        )
        return plan, next_nse_ts, next_crp_ts

    def _pick_greedy_winner(
        self,
        P: dict[SleeveName, float],
        w_eff: dict[SleeveName, float],
        V: dict[SleeveName, float],
        V_tot_new: float,
        in_stress: bool,
        nse_state: RegimeState,
    ) -> SleeveName:
        if max(P.values()) > 0.0:
            return max(TIE_BREAK_ORDER, key=lambda k: P[k])
        if in_stress or nse_state == "CHOP":
            return "yield_reserve"
        active = [k for k in ("nse_core", "crypto_core", "nse_tact") if w_eff[k] > 0]
        if not active:
            return "yield_reserve"
        return min(active, key=lambda k: V[k] / (w_eff[k] * V_tot_new))


def allocate_reserve_rails(
    deposit_inr: float,
    current_liquid_etf_inr: float,
    current_fast_bank_inr: float,
    nse_rail_target: float = 0.80,
) -> dict[Literal["liquid_etf", "fast_bank"], float]:
    """Steer Yield Reserve inflows toward the 80% LIQUIDCASE / 20% Fast Bank FD split."""
    if deposit_inr <= 0:
        return {"liquid_etf": 0.0, "fast_bank": 0.0}
    new_total = current_liquid_etf_inr + current_fast_bank_inr + deposit_inr
    etf_deficit = max(0.0, (nse_rail_target * new_total) - current_liquid_etf_inr)
    bank_deficit = max(0.0, ((1.0 - nse_rail_target) * new_total) - current_fast_bank_inr)
    total_def = etf_deficit + bank_deficit
    if total_def <= 0:
        etf_add = round(deposit_inr * nse_rail_target, 2)
    else:
        etf_add = round(deposit_inr * (etf_deficit / total_def), 2)
    return {"liquid_etf": etf_add, "fast_bank": round(deposit_inr - etf_add, 2)}