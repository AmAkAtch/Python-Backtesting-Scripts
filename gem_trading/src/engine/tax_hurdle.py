from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class RotationCandidate:
    symbol: str
    asset_class: Literal["NSE_EQ", "CRYPTO_VDA", "INR_LIQUID"]
    holding_days: int
    current_price_inr: float
    unit_cost_inr: float
    position_value_inr: float
    expected_6m_edge_pct: float        # Estimated 6-month risk-adjusted improvement (%)
    is_mandatory_exit: bool = False    # True for hard stop-loss or Hard Macro Veto


@dataclass(frozen=True)
class HurdleDecision:
    approved: bool
    reason: str
    estimated_friction_pct: float
    required_edge_pct: float


def evaluate_tax_hurdle(
    cand: RotationCandidate,
    hurdle_buffer_pct: float = 1.5,
    nse_stcg_rate: float = 0.20,
    nse_ltcg_rate: float = 0.125,
    nse_ltcg_days: int = 365,
    ltcg_grace_min_days: int = 335,
    nse_dp_sell_fee_inr: float = 21.24,
    nse_slippage_fees_pct: float = 0.35,
    vda_tax_rate: float = 0.30,
    vda_tds_pct: float = 1.00,
    vda_spread_fees_pct: float = 0.50,
    slab_tax_rate: float = 0.30,
) -> HurdleDecision:
    """
    Gate discretionary asset rotations against Indian tax drag, fixed DP fees,
    slippage, and the 335-364 day LTCG grace window.
    """
    # 1. Survival always beats tax optimization
    if cand.is_mandatory_exit:
        return HurdleDecision(
            approved=True,
            reason="MANDATORY_SURVIVAL_EXIT",
            estimated_friction_pct=0.0,
            required_edge_pct=0.0,
        )

    if cand.current_price_inr <= 0 or cand.position_value_inr <= 0:
        raise ValueError("current_price_inr and position_value_inr must be > 0")

    gain_fraction = max(0.0, (cand.current_price_inr - cand.unit_cost_inr) / cand.current_price_inr)

    # 2. LTCG Grace Window: freeze discretionary exits on profitable NSE lots nearing Day 365
    if (
        cand.asset_class == "NSE_EQ"
        and ltcg_grace_min_days <= cand.holding_days < nse_ltcg_days
        and gain_fraction > 0.0
    ):
        return HurdleDecision(
            approved=False,
            reason=f"BLOCKED_LTCG_GRACE_WINDOW:{cand.holding_days}d",
            estimated_friction_pct=0.0,
            required_edge_pct=float("inf"),
        )

    # 3. Exact Indian friction cost C_friction(A) expressed in % of position value
    if cand.asset_class == "NSE_EQ":
        tau_eff = nse_ltcg_rate if cand.holding_days >= nse_ltcg_days else nse_stcg_rate
        tax_drag_pct = tau_eff * gain_fraction * 100.0
        dp_drag_pct = (nse_dp_sell_fee_inr / cand.position_value_inr) * 100.0
        friction_pct = tax_drag_pct + nse_slippage_fees_pct + dp_drag_pct
    elif cand.asset_class == "CRYPTO_VDA":
        tax_drag_pct = vda_tax_rate * gain_fraction * 100.0
        friction_pct = tax_drag_pct + vda_tds_pct + vda_spread_fees_pct
    else:
        tax_drag_pct = slab_tax_rate * gain_fraction * 100.0
        friction_pct = tax_drag_pct + 0.10

    required_edge = friction_pct + hurdle_buffer_pct
    approved = cand.expected_6m_edge_pct > required_edge
    reason = "APPROVED_CLEARS_HURDLE" if approved else "BLOCKED_INSUFFICIENT_EDGE"

    return HurdleDecision(
        approved=approved,
        reason=reason,
        estimated_friction_pct=round(friction_pct, 4),
        required_edge_pct=round(required_edge, 4),
    )