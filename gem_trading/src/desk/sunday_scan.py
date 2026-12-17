from __future__ import annotations

import math
from pathlib import Path

from src.accounting.tax_ledger import SQLiteTaxLedger
from src.backtest.simulator import DeskOrchestrator, StrategyConfig, WeeklyEvaluation, WeeklyMarketFrame
from src.engine.inflow_router import TrancheMachineState, allocate_reserve_rails
from src.engine.regime_radar import RadarMemory


def load_persisted_radar_memory(ledger: SQLiteTaxLedger) -> tuple[RadarMemory, RadarMemory]:
    row = ledger.conn.execute(
        "SELECT * FROM regime_state ORDER BY week_end_date DESC LIMIT 1"
    ).fetchone()
    if row is None:
        return RadarMemory(prev_state="EXPANSION"), RadarMemory(prev_state="EXPANSION")
    nse_mem = RadarMemory(
        prev_state=row["nse_state"],
        pending_state=row["nse_pending_state"],
        pending_weeks=1 if row["nse_pending_state"] else 0,
    )
    crp_mem = RadarMemory(prev_state=row["crp_state"])
    return nse_mem, crp_mem


def load_persisted_tranches(ledger: SQLiteTaxLedger) -> tuple[TrancheMachineState, TrancheMachineState]:
    rows = {r["market"]: r for r in ledger.conn.execute("SELECT * FROM tranche_state").fetchall()}

    def _to_state(mkt: str) -> TrancheMachineState:
        r = rows.get(mkt)
        if not r:
            return TrancheMachineState(market=mkt)  # type: ignore[arg-type]
        return TrancheMachineState(
            market=mkt,  # type: ignore[arg-type]
            campaign_status=r["campaign_status"],
            tranche1_date=r["tranche1_date"],
            tranche1_ref_low=r["tranche1_ref_low"],
            tranche2_date=r["tranche2_date"],
            aborted_date=r["aborted_date"],
            aborted_index_high=r["aborted_index_high"],
        )

    return _to_state("NSE"), _to_state("CRYPTO")


def render_sunday_action_ticket(ev: WeeklyEvaluation, ledger: SQLiteTaxLedger) -> str:
    """Format a concise 20-minute Monday morning manual execution sheet."""
    lines: list[str] = [
        f"# SUNDAY ACTION TICKET — {ev.week_end_date}",
        "",
        "## 1. Dual-Clock Regime Radars",
        f"- **NSE Radar:** `{ev.nse_radar.state}` (Mult `{ev.nse_radar.multiplier:.2f}`) | Scores: {ev.nse_radar.sub_scores} | Flags: {list(ev.nse_radar.override_flags)}",
        f"- **Crypto Radar:** `{ev.crp_radar.state}` (Mult `{ev.crp_radar.multiplier:.2f}`) | Scores: {ev.crp_radar.sub_scores} | Flags: {list(ev.crp_radar.override_flags)}",
        "",
        "## 2. Exit / Stop-Loss Orders (Execute Monday 9:15 AM)",
    ]

    if not ev.exit_orders:
        lines.append("- None. All open holdings remain above active trailing/GTT stops.")
    else:
        for ex in ev.exit_orders:
            tag = "MANDATORY" if ex.is_mandatory else "TAX-APPROVED ROTATION"
            lines.append(
                f"- **SELL {ex.symbol}** ({ex.sleeve}) | Qty: `{ex.qty}` | Ref: `₹{ex.trigger_price_inr:,.2f}` | [{tag}: {ex.reason}]"
            )

    if ev.blocked_rotations:
        lines.append(f"- *Tax-Hurdle / LTCG Grace Blocked:* {', '.join(ev.blocked_rotations)}")

    lines.extend(
        [
            "",
            f"## 3. Capital Routing Plan (`{ev.routing_plan.mode}` Mode)",
            f"- **Windfall Queue Carryover:** `₹{ev.routing_plan.next_windfall_queue_inr:,.2f}`",
        ]
    )
    if ev.routing_plan.tranche_actions:
        lines.append(f"- **Tranche FSM Events:** {', '.join(ev.routing_plan.tranche_actions)}")

    for sleeve in ("nse_core", "nse_tact", "crypto_core"):
        amt = ev.routing_plan.allocations_inr[sleeve]
        if amt <= 0:
            continue
        cands = ev.selected_tickets[sleeve]
        if not cands:
            lines.append(f"- **{sleeve} (`₹{amt:,.2f}`):** No eligible signal — hold in Cash Dust.")
            continue
        top = cands[0]
        if sleeve in ("nse_core", "nse_tact"):
            qty = math.floor(amt / top.ref_price_inr)
            lines.append(
                f"- **BUY {top.symbol}** (`{sleeve}`) | Budget: `₹{amt:,.2f}` (~`{qty}` sh) | "
                f"**MAX LIMIT: `₹{top.max_entry_price_inr:,.2f}`** (Cancel Wed 3:15 PM if gapped) | "
                f"Standing GTT Stop: `₹{top.initial_stop_inr:,.2f}`"
            )
        else:
            lines.append(
                f"- **BUY {top.symbol}** (`crypto_core`) | Budget: `₹{amt:,.2f}` | "
                f"Max Limit: `₹{top.max_entry_price_inr:,.2f}` | Stop Ref: `₹{top.initial_stop_inr:,.2f}`"
            )

    res_amt = ev.routing_plan.allocations_inr["yield_reserve"]
    if res_amt > 0:
        split = allocate_reserve_rails(
            res_amt,
            ledger.get_bucket_balance("RAIL_LIQUIDCASE"),
            ledger.get_bucket_balance("RAIL_BANK_FD"),
        )
        lines.append(
            f"- **DEPOSIT RESERVE (`₹{res_amt:,.2f}`):** `₹{split['liquid_etf']:,.2f}` -> `LIQUIDCASE` | "
            f"`₹{split['fast_bank']:,.2f}` -> Fast Bank FD Rail"
        )

    return "\n".join(lines) + "\n"


def run_sunday_scan(
    frame: WeeklyMarketFrame,
    db_path: str | Path,
    report_dir: str | Path,
    cfg: StrategyConfig | None = None,
) -> Path:
    """Run live weekly Sunday paper-trading scan using the exact backtester DeskOrchestrator."""
    ledger = SQLiteTaxLedger(db_path)
    try:
        nse_mem, crp_mem = load_persisted_radar_memory(ledger)
        nse_ts, crp_ts = load_persisted_tranches(ledger)
        orchestrator = DeskOrchestrator(cfg)
        ev = orchestrator.evaluate_week(frame, ledger, nse_mem, crp_mem, nse_ts, crp_ts)

        markdown = render_sunday_action_ticket(ev, ledger)
        out_dir = Path(report_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"sunday_{frame.week_end_date}.md"
        out_file.write_text(markdown, encoding="utf-8")
        return out_file
    finally:
        ledger.close()