from __future__ import annotations

import argparse
import hashlib
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from src.accounting.tax_ledger import SQLiteTaxLedger, get_indian_fy
from src.backtest.simulator import BacktestReport, BacktestSimulator, DeskOrchestrator, StrategyConfig
from src.backtest.walk_forward import (
    passes_stage4_gate,
    run_parameter_sensitivity_suite,
    run_walk_forward_slices,
)
from src.contracts import FillEvent
from src.desk.sunday_scan import (
    load_persisted_radar_memory,
    load_persisted_tranches,
    render_sunday_action_ticket,
)
from src.engine.feature_builder import build_weekly_market_frames
from src.ingest.http_client import CurlCffiFetcher
from src.ingest.warehouse import LocalParquetWarehouse
from src.ingest.nse_flows_macro import seed_fii_dii_from_csv, sync_nse_macro_warehouse


def _load_strategy_config(params_path: Path, universe_path: Path, inflow_override: float | None = None) -> tuple[StrategyConfig, str]:
    """Load locked YAML configs (with safe defaults) and compute deterministic SHA-256 hash."""
    h = hashlib.sha256()
    raw_params: dict[str, Any] = {}
    raw_univ: dict[str, Any] = {}

    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        yaml = None

    for p, target in ((params_path, raw_params), (universe_path, raw_univ)):
        if p.exists():
            content = p.read_bytes()
            h.update(content)
            if yaml is not None:
                loaded = yaml.safe_load(content.decode("utf-8")) or {}
                target.update(loaded)

    gp = raw_params.get("global_params", {})
    st = raw_univ.get("small_ticket", {})
    tax_nse = raw_univ.get("friction_and_tax_assumptions", {}).get("nse", {})
    tax_crp = raw_univ.get("friction_and_tax_assumptions", {}).get("crypto_vda", {})

    base_inflow = inflow_override if inflow_override is not None else float(st.get("base_monthly_inflow_inr", 5000.0))
    cfg = StrategyConfig(
        hysteresis_weeks=int(gp.get("hysteresis_weeks", 2)),
        base_atr_mult=float(gp.get("base_atr_mult", 2.0)),
        vcp_ratio_max=float(gp.get("vcp_ratio_max", 0.75)),
        max_ext_atr=float(gp.get("max_breakout_ext_atr", 1.5)),
        hurdle_buffer_pct=float(gp.get("hurdle_buffer_pct", 1.5)),
        base_monthly_inflow_inr=base_inflow,
        min_ticket_inr=float(st.get("min_viable_ticket_inr", 5000.0)),
        nse_dp_sell_fee_inr=float(tax_nse.get("dp_sell_charge_inr", 21.24)),
        nse_slippage_rate=float(tax_nse.get("est_slippage_and_fees_pct", 0.35)) / 100.0,
        crypto_spread_rate=float(tax_crp.get("est_spread_and_fees_pct", 0.50)) / 100.0,
        crypto_tds_rate=float(tax_crp.get("tds_rate", 0.01)),
    )
    return cfg, h.hexdigest()[:12] or "defaults"


def _sundays_between(start_iso: str, end_iso: str) -> list[str]:
    start = date.fromisoformat(start_iso)
    end = date.fromisoformat(end_iso)
    days_until_sun = (6 - start.weekday()) % 7
    cur = start + timedelta(days=days_until_sun)
    out: list[str] = []
    while cur <= end:
        out.append(cur.isoformat())
        cur += timedelta(days=7)
    return out


def _latest_sunday(ref: date | None = None) -> str:
    d = ref or date.today()
    days_since_sun = (d.weekday() + 1) % 7
    return (d - timedelta(days=days_since_sun)).isoformat()


def _print_report_table(title: str, rows: list[tuple[str, BacktestReport, bool]]) -> None:
    print(f"\n=== {title} ===")
    header = (
        f"{'Run':<28} {'Contrib ₹':>11} {'Hybrid ₹':>11} {'Shadow ₹':>11} "
        f"{'Tax ₹':>9} {'H-XIRR':>8} {'S-XIRR':>8} {'Alpha':>8} {'MaxDD':>7} {'Gaps':>5} {'Gate':>6}"
    )
    print(header)
    print("-" * len(header))
    for label, rep, passed in rows:
        gate = "PASS" if passed else "FAIL"
        print(
            f"{label:<28} {rep.total_contributed_inr:>11,.0f} {rep.hybrid_final_nav_inr:>11,.0f} "
            f"{rep.shadow_sip_final_nav_inr:>11,.0f} {rep.total_est_tax_inr:>9,.0f} "
            f"{rep.hybrid_post_tax_xirr_pct:>7.2f}% {rep.shadow_sip_xirr_pct:>7.2f}% "
            f"{rep.net_alpha_xirr_pct:>+7.2f}% {rep.max_drawdown_pct:>6.2f}% "
            f"{rep.skipped_gap_orders:>5d} {gate:>6}"
        )


def _persist_sunday_state(ledger: SQLiteTaxLedger, ev: Any) -> None:
    """Persist Sunday Layer 1 regime snapshot and Layer 2 tranche FSM state atomically."""
    nse_s = ev.nse_radar.sub_scores
    crp_s = ev.crp_radar.sub_scores
    with ledger.conn:
        ledger.conn.execute(
            """
            INSERT OR REPLACE INTO regime_state (
                week_end_date, nse_breadth_score, nse_vix_eff_score, nse_flow_score,
                nse_state, nse_multiplier, nse_pending_state, nse_breadth_thrust,
                crp_trend_score, crp_liq_score, crp_fund_score,
                crp_state, crp_multiplier, crp_macro_veto
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ev.week_end_date,
                nse_s.get("breadth", 0),
                nse_s.get("vix_eff", 0),
                nse_s.get("flow", 0),
                ev.nse_radar.state,
                ev.nse_radar.multiplier,
                ev.next_nse_mem.pending_state,
                int("BREADTH_THRUST" in ev.nse_radar.override_flags),
                crp_s.get("trend", 0),
                crp_s.get("liquidity", 0),
                crp_s.get("funding", 0),
                ev.crp_radar.state,
                ev.crp_radar.multiplier,
                int("CRYPTO_MACRO_VETO" in ev.crp_radar.override_flags),
            ),
        )
        for ts in (ev.next_nse_tranche, ev.next_crp_tranche):
            ledger.conn.execute(
                """
                INSERT OR REPLACE INTO tranche_state (
                    market, campaign_status, tranche1_date, tranche1_ref_low,
                    tranche2_date, aborted_date, aborted_index_high
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts.market,
                    ts.campaign_status,
                    ts.tranche1_date,
                    ts.tranche1_ref_low,
                    ts.tranche2_date,
                    ts.aborted_date,
                    ts.aborted_index_high,
                ),
            )


# ---------------------------------------------------------------------------
# Subcommand Handlers
# ---------------------------------------------------------------------------

def cmd_backfill(args: argparse.Namespace) -> int:
    data_root = Path(args.data_root)
    symbols = [s.strip().upper() for s in args.crypto_symbols.split(",") if s.strip()]
    fetcher = CurlCffiFetcher(delay_sec=args.delay)
    warehouse = LocalParquetWarehouse(fetcher=fetcher, data_root=data_root, crypto_symbols=symbols)

    cur = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)
    loaded_days = 0
    skipped_holidays = 0
    quarantined_all: set[str] = set()

    if not args.crypto_only:
        while cur <= end:
            if cur.weekday() < 5:
                try:
                    q_isins = warehouse.upsert_nse_day(cur)
                    quarantined_all.update(q_isins)
                    loaded_days += 1
                    print(f"[NSE] Loaded {cur.isoformat()} (quarantined={len(q_isins)})")
                except Exception as exc:
                    skipped_holidays += 1
                    print(f"[NSE] Skipped {cur.isoformat()} ({exc})")
            cur += timedelta(days=1)

    if args.seed_fii_csv:
        seed_fii_dii_from_csv(Path(args.seed_fii_csv), data_root / "silver" / "fii_dii_daily.parquet")
        print(f"[Macro] Seeded FII/DII history from {args.seed_fii_csv}")

    if not args.crypto_only:
        macro_df = sync_nse_macro_warehouse(fetcher, data_root, start_date=args.start, end_date=args.end)
        print(f"[Macro] Synced nse_macro_daily.parquet ({macro_df.height:,} rows)")

    manifest = warehouse.sync_as_of(args.end)
    print("\n=== Backfill Summary ===")
    print(f"NSE sessions loaded : {loaded_days} (skipped holidays/errors: {skipped_holidays})")
    print(f"Quarantined ISINs   : {len(quarantined_all)}")
    print(f"Silver manifest SHA : {manifest.content_hash[:16]}")
    for rel, count in sorted(manifest.row_counts.items()):
        print(f"  - {rel}: {count:,} rows")
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    cfg, params_hash = _load_strategy_config(Path(args.params), Path(args.universe), args.inflow)
    sundays = _sundays_between(args.start, args.end)
    if not sundays:
        print("Error: No Sundays found in requested date range.", file=sys.stderr)
        return 2

    silver_dir = Path(args.data_root) / "silver"
    frames = build_weekly_market_frames(
        silver_dir=silver_dir,
        week_end_dates=sundays,
        base_monthly_inflow_inr=cfg.base_monthly_inflow_inr,
        include_next_monday=True,
    )
    if not frames:
        print("Error: No aligned market frames built from silver Parquet files.", file=sys.stderr)
        return 2

    db_path = Path(args.db)
    if args.reset_db and db_path.exists():
        db_path.unlink()

    sim = BacktestSimulator(db_path=db_path, cfg=cfg)
    try:
        full_rep = sim.run(frames)
    finally:
        sim.ledger.close()

    rows: list[tuple[str, BacktestReport, bool]] = [
        (f"FULL ({params_hash})", full_rep, passes_stage4_gate(full_rep))
    ]
    if args.walk_forward:
        wf_results = run_walk_forward_slices(
            frames, window_weeks=args.window_weeks, step_weeks=args.step_weeks, cfg=cfg
        )
        rows.extend((r.label, r.report, r.passed_survival_gate) for r in wf_results)

    _print_report_table("Module E Tax-Accurate Backtest", rows)
    if not full_rep.conservation_ok:
        print("CRITICAL: Ledger conservation invariant FAILED.", file=sys.stderr)
        return 1
    return 0 if all(p for _, _, p in rows) else 1


def cmd_stress_test(args: argparse.Namespace) -> int:
    cfg, params_hash = _load_strategy_config(Path(args.params), Path(args.universe), args.inflow)
    sundays = _sundays_between(args.start, args.end)
    silver_dir = Path(args.data_root) / "silver"
    frames = build_weekly_market_frames(
        silver_dir=silver_dir,
        week_end_dates=sundays,
        base_monthly_inflow_inr=cfg.base_monthly_inflow_inr,
        include_next_monday=True,
    )
    if not frames:
        print("Error: No frames built for stress test.", file=sys.stderr)
        return 2

    results = run_parameter_sensitivity_suite(frames, base_cfg=cfg, shock_pct=args.shock_pct)
    rows = [(r.label, r.report, r.passed_survival_gate) for r in results]
    _print_report_table(f"±{int(args.shock_pct * 100)}% Parameter Sensitivity Sweep (cfg={params_hash})", rows)

    passed_cnt = sum(1 for r in results if r.passed_survival_gate)
    print(f"\nRobustness Score: {passed_cnt}/{len(results)} variants passed Stage 4 survival gate.")
    return 0 if passed_cnt >= max(1, int(0.8 * len(results))) else 1


def cmd_sunday_scan(args: argparse.Namespace) -> int:
    scan_date = args.date or _latest_sunday()
    cfg, params_hash = _load_strategy_config(Path(args.params), Path(args.universe), args.inflow)
    data_root = Path(args.data_root)

    if args.sync_first:
        fetcher = CurlCffiFetcher()
        warehouse = LocalParquetWarehouse(fetcher=fetcher, data_root=data_root)
        manifest = warehouse.sync_as_of(scan_date)
        # Refresh latest Friday Bhavcopy (walks back up to 4 days for holidays) + macro table
        scan_dt = date.fromisoformat(scan_date)
        for offset in range(1, 5):
            cand = scan_dt - timedelta(days=offset)
            if cand.weekday() < 5:
                try:
                    warehouse.upsert_nse_day(cand)
                    break
                except Exception:
                    continue
        sync_nse_macro_warehouse(
            fetcher,
            data_root,
            start_date=(scan_dt - timedelta(days=400)).isoformat(),
            end_date=scan_date,
        )
        print(f"[Sync] Silver manifest SHA: {manifest.content_hash[:16]}")

    frames = build_weekly_market_frames(
        silver_dir=data_root / "silver",
        week_end_dates=[scan_date],
        base_monthly_inflow_inr=cfg.base_monthly_inflow_inr,
        include_next_monday=False,
    )
    if not frames:
        print(f"Error: Could not build market frame as of {scan_date}.", file=sys.stderr)
        return 2

    ledger = SQLiteTaxLedger(args.db)
    try:
        nse_mem, crp_mem = load_persisted_radar_memory(ledger)
        nse_ts, crp_ts = load_persisted_tranches(ledger)
        ev = DeskOrchestrator(cfg).evaluate_week(frames[0], ledger, nse_mem, crp_mem, nse_ts, crp_ts)
        ticket_md = render_sunday_action_ticket(ev, ledger)

        if args.commit_state:
            _persist_sunday_state(ledger, ev)

        out_dir = Path(args.report_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"sunday_{scan_date}.md"
        out_file.write_text(f"<!-- params_hash={params_hash} -->\n{ticket_md}", encoding="utf-8")

        print(ticket_md)
        state_msg = "COMMITTED to SQLite" if args.commit_state else "DRY-RUN (pass --commit-state to persist)"
        print(f"Saved report -> {out_file} | Radar/Tranche state: {state_msg}")
    finally:
        ledger.close()
    return 0


def cmd_log_fill(args: argparse.Namespace) -> int:
    ledger = SQLiteTaxLedger(args.db)
    try:
        event_id = args.event_id or f"manual_{args.date}_{args.side.lower()}_{args.symbol}_{args.qty}"
        gross = round(args.qty * args.price, 2)

        # Auto-apply Indian statutory defaults when charges/TDS omitted
        charges = args.charges
        if charges is None:
            if args.asset_class == "NSE_EQ":
                charges = round(gross * 0.0035 + (21.24 if args.side == "SELL" else 0.0), 2)
            elif args.asset_class == "CRYPTO_VDA":
                charges = round(gross * 0.0050, 2)
            else:
                charges = 0.0

        tds = args.tds
        if tds is None:
            tds = round(gross * 0.01, 2) if (args.asset_class == "CRYPTO_VDA" and args.side == "SELL") else 0.0

        # Optionally record fresh payday external inflow in same CLI invocation
        if args.inflow and args.inflow > 0:
            ledger.record_cash_movement(
                event_id=f"{event_id}_ext_inflow",
                event_date=args.date,
                bucket="EXTERNAL_INFLOW",
                delta_inr=args.inflow,
                ref_note="MANUAL_PAYDAY",
            )

        fill = FillEvent(
            event_id=event_id,
            fill_date=args.date,
            sleeve=args.sleeve,
            asset_class=args.asset_class,
            isin_or_pair=args.isin_or_pair,
            symbol=args.symbol.upper(),
            side=args.side,
            qty=args.qty,
            price_inr=args.price,
            direct_charges_inr=charges,
            tds_deducted_inr=tds,
            fx_usdinr=args.fx_usdinr,
            is_tranche1_probe=args.probe,
        )
        ledger.record_fill(fill, initial_stop_inr=args.stop)

        # Handle Cash Dust on BUY or Reserve Rail credit on SELL
        if args.side == "BUY" and args.budget is not None:
            spent = round(gross + charges, 2)
            dust = round(args.budget - spent, 2)
            if dust > 1e-6:
                ledger.record_cash_movement(
                    event_id=f"{event_id}_dust",
                    event_date=args.date,
                    bucket="CASH_DUST",
                    delta_inr=dust,
                    ref_note=f"LEFT_FROM_{args.symbol.upper()}",
                )
                print(f"[Dust] Added ₹{dust:,.2f} leftover integer-share dust to CASH_DUST.")
        elif args.side == "SELL" and not args.no_credit_rail:
            rail = "RAIL_BANK_FD" if args.asset_class == "CRYPTO_VDA" else "RAIL_LIQUIDCASE"
            net_proceeds = round(gross - charges, 2)
            ledger.record_cash_movement(
                event_id=f"{event_id}_proceeds",
                event_date=args.date,
                bucket=rail,
                delta_inr=net_proceeds,
                ref_note=f"SELL_{args.symbol.upper()}",
            )
            print(f"[Reserve] Credited ₹{net_proceeds:,.2f} net proceeds to {rail}.")

        fy = get_indian_fy(args.date)
        fy_sum = ledger.get_fy_tax_summary(fy)
        conserved = ledger.verify_conservation_invariant()
        print(f"\nLogged {args.side} {args.qty} {args.symbol.upper()} @ ₹{args.price:,.2f} (charges=₹{charges:,.2f}, TDS=₹{tds:,.2f})")
        print(f"Cash Dust Balance : ₹{ledger.get_bucket_balance('CASH_DUST'):,.2f}")
        print(f"Conservation Check: {'OK' if conserved else 'DRIFT DETECTED (check inflow/reserve entries)'}")
        if fy_sum:
            print(
                f"{fy} Tax Pool : STCG=₹{fy_sum['nse_stcg_net_inr']:,.2f} | "
                f"LTCG=₹{fy_sum['nse_ltcg_net_inr']:,.2f} | "
                f"VDA Gains=₹{fy_sum['vda_taxable_gains_inr']:,.2f} | "
                f"Est Tax=₹{fy_sum['total_est_tax_inr']:,.2f}"
            )
    finally:
        ledger.close()
    return 0


# ---------------------------------------------------------------------------
# Argument Parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="quant-desk",
        description="NSE + Crypto Fixed-Monthly-Inflow Hybrid Quant Desk CLI",
    )
    p.add_argument("--params", default="config/params_locked.yaml", help="Path to params_locked.yaml")
    p.add_argument("--universe", default="config/universe_rules.yaml", help="Path to universe_rules.yaml")
    p.add_argument("--data-root", default="data", help="Root directory containing raw/, silver/, ledger/")
    p.add_argument("--db", default="data/ledger/quant_desk.db", help="Path to SQLite ledger DB")

    sub = p.add_subparsers(dest="command", required=True)

    # 1. backfill
    bf = sub.add_parser("backfill", help="Download free NSE Bhavcopy + Binance + DefiLlama into silver Parquet")
    bf.add_argument("--start", required=True, help="Start date (YYYY-MM-DD)")
    bf.add_argument("--end", required=True, help="End date (YYYY-MM-DD)")
    bf.add_argument("--crypto-symbols", default="BTCUSDT,ETHUSDT,SOLUSDT", help="Comma-separated Binance spot pairs")
    bf.add_argument("--delay", type=float, default=1.2, help="Polite request delay (seconds)")
    bf.add_argument("--crypto-only", action="store_true", help="Skip NSE daily loop and sync crypto only")
    bf.add_argument("--seed-fii-csv", default=None, help="Optional historical FII/DII CSV to seed before sync")
    bf.set_defaults(func=cmd_backfill)

    # 2. backtest
    bt = sub.add_parser("backtest", help="Run Indian-tax-accurate event-driven backtest vs Shadow SIP")
    bt.add_argument("--start", required=True, help="Backtest start date (YYYY-MM-DD)")
    bt.add_argument("--end", required=True, help="Backtest end date (YYYY-MM-DD)")
    bt.add_argument("--inflow", type=float, default=None, help="Override monthly inflow (INR)")
    bt.add_argument("--walk-forward", action="store_true", help="Also run rolling out-of-sample walk-forward slices")
    bt.add_argument("--window-weeks", type=int, default=104, help="Walk-forward slice length in weeks")
    bt.add_argument("--step-weeks", type=int, default=52, help="Walk-forward step size in weeks")
    bt.add_argument("--reset-db", action="store_true", help="Delete existing backtest DB before running")
    bt.set_defaults(func=cmd_backtest)

    # 3. stress-test
    st = sub.add_parser("stress-test", help="Run ±20%% parameter perturbation sensitivity sweep")
    st.add_argument("--start", required=True, help="Start date (YYYY-MM-DD)")
    st.add_argument("--end", required=True, help="End date (YYYY-MM-DD)")
    st.add_argument("--inflow", type=float, default=None, help="Override monthly inflow (INR)")
    st.add_argument("--shock-pct", type=float, default=0.20, help="Perturbation fraction (default 0.20)")
    st.set_defaults(func=cmd_stress_test)

    # 4. sunday-scan
    ss = sub.add_parser("sunday-scan", help="Generate weekly Sunday Action Ticket for Monday manual execution")
    ss.add_argument("--date", default=None, help="Sunday ISO date (defaults to most recent Sunday)")
    ss.add_argument("--inflow", type=float, default=None, help="Override monthly inflow (INR)")
    ss.add_argument("--report-dir", default="reports", help="Directory for Markdown Action Tickets")
    ss.add_argument("--sync-first", action="store_true", help="Sync latest crypto/stablecoin feeds before scan")
    ss.add_argument("--commit-state", action="store_true", help="Persist updated regime & tranche state to SQLite")
    ss.set_defaults(func=cmd_sunday_scan)

    # 5. log-fill
    lf = sub.add_parser("log-fill", help="Record a Monday manual BUY/SELL fill into SQLite FIFO tax ledger")
    lf.add_argument("--date", required=True, help="Fill date (YYYY-MM-DD)")
    lf.add_argument("--sleeve", required=True, choices=["nse_core", "nse_tact", "crypto_core", "yield_reserve"])
    lf.add_argument("--asset-class", required=True, choices=["NSE_EQ", "CRYPTO_VDA", "INR_LIQUID"])
    lf.add_argument("--isin-or-pair", required=True, help="NSE ISIN (INE...) or Crypto pair (BTCUSDT)")
    lf.add_argument("--symbol", required=True, help="Ticker symbol (e.g., RELIANCE, BTC)")
    lf.add_argument("--side", required=True, choices=["BUY", "SELL"])
    lf.add_argument("--qty", required=True, type=float, help="Executed quantity")
    lf.add_argument("--price", required=True, type=float, help="Executed price per unit (INR)")
    lf.add_argument("--charges", type=float, default=None, help="Exact contract-note charges (INR)")
    lf.add_argument("--tds", type=float, default=None, help="Exact 1%% Crypto TDS deducted (INR)")
    lf.add_argument("--budget", type=float, default=None, help="Allocated ticket budget on BUY (auto-logs CASH_DUST)")
    lf.add_argument("--inflow", type=float, default=None, help="Optional fresh payday inflow to credit simultaneously")
    lf.add_argument("--stop", type=float, default=None, help="Standing GTT stop-loss price (INR)")
    lf.add_argument("--fx-usdinr", type=float, default=None, help="USD/INR rate for Crypto audit trail")
    lf.add_argument("--probe", action="store_true", help="Tag as Tranche-1 Probe lot (-12%% stop)")
    lf.add_argument("--event-id", default=None, help="Optional explicit idempotency key")
    lf.add_argument("--no-credit-rail", action="store_true", help="Skip auto-crediting SELL proceeds to reserve rail")
    lf.set_defaults(func=cmd_log_fill)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())