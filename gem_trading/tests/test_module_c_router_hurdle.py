import pytest

from src.contracts import PortfolioView, RadarSnapshot, SignalTicket
from src.engine.inflow_router import (
    AdaptiveInflowRouter,
    MarketPriceContext,
    TrancheMachineState,
    allocate_reserve_rails,
    step_tranche_fsm,
)
from src.engine.tax_hurdle import RotationCandidate, evaluate_tax_hurdle


def _radar(market: str, state: str, mult: float) -> RadarSnapshot:
    return RadarSnapshot(market=market, week_end_date="2026-12-13", state=state, multiplier=mult, sub_scores={}, override_flags=())


def test_ltcg_grace_window_and_mandatory_exit_bypass() -> None:
    near_ltcg = RotationCandidate(
        symbol="COREA",
        asset_class="NSE_EQ",
        holding_days=350,
        current_price_inr=1400.0,
        unit_cost_inr=1000.0,
        position_value_inr=14_000.0,
        expected_6m_edge_pct=25.0,
        is_mandatory_exit=False,
    )
    res_block = evaluate_tax_hurdle(near_ltcg)
    assert res_block.approved is False
    assert "BLOCKED_LTCG_GRACE_WINDOW" in res_block.reason

    # Hard stop-loss always bypasses LTCG grace window
    forced = RotationCandidate(**{**near_ltcg.__dict__, "is_mandatory_exit": True})
    res_force = evaluate_tax_hurdle(forced)
    assert res_force.approved is True
    assert res_force.reason == "MANDATORY_SURVIVAL_EXIT"


def test_small_ticket_dp_drag_and_crypto_vda_hurdle() -> None:
    # NSE ₹5,000 lot with 25% gain (gain_fraction=0.20), STCG 20% -> 4.0% tax + 0.35% slip + 0.4248% DP = 4.7748%
    nse_cand = RotationCandidate("TEST", "NSE_EQ", 200, 125.0, 100.0, 5000.0, expected_6m_edge_pct=5.5)
    res_nse = evaluate_tax_hurdle(nse_cand)
    assert res_nse.approved is False
    assert res_nse.required_edge_pct == pytest.approx(6.2748, rel=1e-3)

    # Crypto VDA with 50% gain (gain_fraction=1/3) -> 10% VDA + 1% TDS + 0.5% spread + 1.5% buf = 13.0%
    crp_cand = RotationCandidate("SOL", "CRYPTO_VDA", 120, 150.0, 100.0, 15_000.0, expected_6m_edge_pct=13.5)
    res_crp = evaluate_tax_hurdle(crp_cand)
    assert res_crp.approved is True
    assert res_crp.required_edge_pct == pytest.approx(13.0, rel=1e-4)


def test_greedy_routing_cash_dust_and_windfall_staging() -> None:
    router = AdaptiveInflowRouter(base_monthly_inflow_inr=5000.0, min_ticket_inr=5000.0)
    nse_exp = _radar("NSE", "EXPANSION", 1.0)
    crp_exp = _radar("CRYPTO", "EXPANSION", 1.0)

    # 1. Month 1 with ₹1,400 dust carried over -> Greedy deploys ₹6,400 into nse_core
    pv_start = PortfolioView(
        as_of_date="2026-05-03",
        sleeve_values_inr={"nse_core": 0.0, "nse_tact": 0.0, "crypto_core": 0.0, "yield_reserve": 0.0},
        cash_dust_inr=1400.0,
        windfall_queue_inr=0.0,
        reserve_rails_inr={"liquid_etf": 0.0, "fast_bank": 0.0},
    )
    plan1 = router.route(pv_start, inflow_inr=5000.0, nse_radar=nse_exp, crp_radar=crp_exp, tickets=[])
    assert plan1.mode == "GREEDY"
    assert plan1.allocations_inr["nse_core"] == pytest.approx(6400.0)

    # 2. Sudden ₹50,000 bonus on ₹20,000 portfolio -> velocity cap = max(10k, 12% of 20k) = ₹10,000
    pv_bonus = PortfolioView(
        as_of_date="2026-06-07",
        sleeve_values_inr={"nse_core": 10000.0, "nse_tact": 0.0, "crypto_core": 5000.0, "yield_reserve": 5000.0},
        cash_dust_inr=0.0,
        windfall_queue_inr=0.0,
        reserve_rails_inr={"liquid_etf": 4000.0, "fast_bank": 1000.0},
    )
    tact_sig = SignalTicket("nse_tact", "VCPCO", "INE9", 0.2, 1000.0, 1020.0, 920.0)
    plan_bonus = router.route(pv_bonus, inflow_inr=50_000.0, nse_radar=nse_exp, crp_radar=crp_exp, tickets=[tact_sig])
    assert sum(plan_bonus.allocations_inr.values()) == pytest.approx(10_000.0)
    assert plan_bonus.next_windfall_queue_inr == pytest.approx(40_000.0)


def test_w_shaped_double_dip_abort_and_8_week_cooldown_override() -> None:
    nse_exp = _radar("NSE", "EXPANSION", 1.0)
    nse_str = _radar("NSE", "STRESS", 0.25)

    # Step 1: Stress -> Expansion triggers 25% Probe T1 (25% of ₹22,500 = ₹5,625)
    t1 = step_tranche_fsm(
        state=TrancheMachineState(market="NSE", campaign_status="IDLE"),
        radar=nse_exp,
        price_ctx=MarketPriceContext("STRESS", week_close=20_000.0, week_low=19_200.0, week_high=20_300.0),
        as_of_date="2026-01-04",
        available_market_excess_inr=22_500.0,
    )
    assert t1.next_state.campaign_status == "T1_ACTIVE"
    assert t1.is_tranche1_probe is True
    assert t1.deploy_inr == pytest.approx(5625.0)

    # Step 2: Double-dip back to STRESS two weeks later -> Dead-Cat Abort into COOLDOWN
    abort = step_tranche_fsm(
        state=t1.next_state,
        radar=nse_str,
        price_ctx=MarketPriceContext("EXPANSION", week_close=18_900.0, week_low=18_500.0, week_high=21_000.0),
        as_of_date="2026-01-18",
        available_market_excess_inr=16_875.0,
    )
    assert abort.next_state.campaign_status == "COOLDOWN"
    assert abort.deploy_inr == 0.0

    # Step 3: False bounce 3 weeks later below aborted high (20,500 <= 21,000) -> BLOCKED
    blocked = step_tranche_fsm(
        state=abort.next_state,
        radar=nse_exp,
        price_ctx=MarketPriceContext("STRESS", week_close=20_500.0, week_low=19_800.0, week_high=20_600.0),
        as_of_date="2026-02-08",
        available_market_excess_inr=16_875.0,
    )
    assert blocked.next_state.campaign_status == "COOLDOWN"
    assert blocked.deploy_inr == 0.0

    # Step 4: Breakout strictly above aborted high (21,500 > 21,000) -> clears cooldown & resets IDLE
    cleared = step_tranche_fsm(
        state=abort.next_state,
        radar=nse_exp,
        price_ctx=MarketPriceContext("STRESS", week_close=21_500.0, week_low=20_900.0, week_high=21_600.0),
        as_of_date="2026-02-15",
        available_market_excess_inr=16_875.0,
    )
    assert cleared.next_state.campaign_status == "T1_ACTIVE"
    assert cleared.deploy_inr == pytest.approx(5000.0)  # 25% of 16,875 = 4,218.75 -> floored to ₹5,000


def test_dual_rail_reserve_steering() -> None:
    split = allocate_reserve_rails(deposit_inr=5000.0, current_liquid_etf_inr=8000.0, current_fast_bank_inr=0.0)
    # New total = 13,000 -> bank target 20% = 2,600, ETF target 80% = 10,400 (deficits: 2,400 ETF, 2,600 Bank)
    assert split["liquid_etf"] == pytest.approx(2400.0)
    assert split["fast_bank"] == pytest.approx(2600.0)