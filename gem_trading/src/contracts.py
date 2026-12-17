from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

RegimeState = Literal["EXPANSION", "CHOP", "STRESS"]
SleeveName = Literal["nse_core", "nse_tact", "crypto_core", "yield_reserve"]
ClockMode = Literal["BACKTEST", "PAPER"]


@dataclass(frozen=True)
class SilverManifest:
    as_of_date: str
    content_hash: str
    row_counts: dict[str, int]
    quarantined_isins: tuple[str, ...] = ()


@dataclass(frozen=True)
class RadarSnapshot:
    market: Literal["NSE", "CRYPTO"]
    week_end_date: str
    state: RegimeState
    multiplier: float
    sub_scores: dict[str, int]
    override_flags: tuple[str, ...]


@dataclass(frozen=True)
class SignalTicket:
    sleeve: Literal["nse_core", "nse_tact", "crypto_core"]
    symbol: str
    isin_or_pair: str
    score: float
    ref_price_inr: float
    max_entry_price_inr: float
    initial_stop_inr: float
    is_tranche1_probe: bool = False


@dataclass(frozen=True)
class PortfolioView:
    as_of_date: str
    sleeve_values_inr: dict[SleeveName, float]
    cash_dust_inr: float
    windfall_queue_inr: float
    reserve_rails_inr: dict[Literal["liquid_etf", "fast_bank"], float]
    tactical_recent_payoff_mult: float = 1.0


@dataclass(frozen=True)
class RoutingPlan:
    plan_version: str
    event_id: str
    as_of_date: str
    mode: Literal["GREEDY", "PROPORTIONAL"]
    allocations_inr: dict[SleeveName, float]
    next_cash_dust_inr: float
    next_windfall_queue_inr: float
    tranche_actions: tuple[str, ...]
    blocked_rotations: tuple[str, ...]


@dataclass(frozen=True)
class FillEvent:
    event_id: str
    fill_date: str
    sleeve: SleeveName
    asset_class: Literal["NSE_EQ", "CRYPTO_VDA", "INR_LIQUID"]
    isin_or_pair: str
    symbol: str
    side: Literal["BUY", "SELL"]
    qty: float
    price_inr: float
    direct_charges_inr: float
    tds_deducted_inr: float = 0.0
    fx_usdinr: float | None = None
    is_tranche1_probe: bool = False

@dataclass(frozen=True)
class PercentageMetrics:
    """Size-neutral, flow-stripped percentage performance telemetry."""
    twr_cagr_pct: float
    shadow_twr_cagr_pct: float
    twr_excess_log_pts: float          # 100 * ln((1 + strat) / (1 + shadow))
    twr_max_drawdown_pct: float        # True strategy DD undistorted by inflows
    closed_trades: int
    win_rate_pct: float
    mean_trade_ret_pct: float
    median_trade_ret_pct: float
    size_neutral_profit_factor: float  # sum(win_ret%) / sum(|loss_ret%|)
    top5_equity_impact_share_pct: float
    twr_beta: float
    up_capture_pct: float
    down_capture_pct: float

class MarketDataProvider(Protocol):
    def sync_as_of(self, as_of_date: str) -> SilverManifest: ...


class SignalEngine(Protocol):
    def evaluate(
        self,
        as_of_date: str,
        manifest: SilverManifest,
    ) -> tuple[RadarSnapshot, RadarSnapshot, list[SignalTicket]]: ...


class InflowRouter(Protocol):
    def route(
        self,
        portfolio: PortfolioView,
        inflow_inr: float,
        nse_radar: RadarSnapshot,
        crp_radar: RadarSnapshot,
        tickets: list[SignalTicket],
    ) -> RoutingPlan: ...


class TaxLedgerRepository(Protocol):
    def record_fill(self, fill: FillEvent) -> None: ...
    def verify_conservation_invariant(self, tolerance_inr: float = 1.0) -> bool: ...