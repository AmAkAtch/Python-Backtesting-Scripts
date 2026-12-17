# QUANT_DESK_CODEX.md — Living A-to-Z Strategy, Architecture & Decision Log

> **Document Type:** Standalone Living Text Document (`QUANT_DESK_CODEX.md`)  
> **Last Updated:** Monday, December 14, 2026 (IST)  
> **Audience:** Future collaborators, auditors, or your future self—anyone reading from zero should understand *what* we built, *how* every piece works, *why* each decision exists, and *what* was rejected.

---

## 0. How to Use This Document (Read First)

This file is the **single source of truth** for the NSE + Crypto Fixed-Monthly-Inflow Hybrid Quant Desk.

* **Never treat code comments as strategy rationale.** Strategy rules live in **Sections 2–5**; decision history and rejected ideas live in **Section 7**.
* **Update rule (every change):** Whenever a parameter, tax assumption, schema column, or deployment rule changes, append one row to **Section 7 (ADR Log)** and bump the version tag in **Section 8**.
* **Execution truth:** The system produces **manual / paper-trade signals** (weekly Sunday review + monthly payday routing), not autonomous high-frequency bots.

---

## 1. Executive Summary (A-to-Z in 60 Seconds)

We built a **tax-aware, regime-gated, monthly-inflow-routed portfolio system** for **NSE equities** and **liquid Crypto** (modeled around a starting **₹5,000/month** recurring inflow, scaling seamlessly to larger tickets).

* **Core Thesis:** Retail investors cannot beat institutional HFT on latency, so our edge comes from **small-capacity liquidity** (mid-caps/select alts), **behavioral patience** (standing GTT stops + hysteresis), **tax-aware sleeve placement**, and **dynamic inflow routing** (rebalancing mostly with fresh cash rather than tax-triggering sells).
* **Architecture:** Four-layer hybrid (**Dual-Clock Regime Radar** → **Tax-Aware Barbell** → **Stateful Dynamic Inflow Router** → **Friction Gate & Manual Desk**), implemented across **five modular bounded contexts** (`A: Ingestion`, `B: Signal Kernel`, `C: Router & Gate`, `D: Tax Ledger`, `E: Clock & Harness`).
* **Data & Storage:** Zero-cost public feeds (`nsearchives.nseindia.com`, `yfinance`, `data-api.binance.vision`, DefiLlama) → immutable `data/raw/` → year-partitioned Parquet (`data/silver/`) → ACID SQLite (`data/ledger/quant_desk.db`).

---

## 2. Market Physics & Indian Friction Reality

Why NSE and Crypto cannot share one naive indicator or one tax bucket:

| Dimension | NSE Equities | Crypto (VDA) | Operational Consequence |
| :--- | :--- | :--- | :--- |
| **Trading Hours** | Session-based, weekday gaps, circuit bands | 24/7/365, weekend liquidity gaps | Separate weekly clocks; standing GTT/catastrophe stops required |
| **Primary Edge** | Earnings drift, institutional flows, breadth | Macro trend, liquidity impulses, leverage cycles | Two independent regime radars; no single blended score |
| **Loss Offsetting** | Losses offset gains (STCL/LTCL carry-forward rules) | **No cross-trade loss offsetting** in VDA accounting | High-churn crypto trading is mathematically punished |
| **Tax & Friction** | STT, brokerage, ₹21.24 DP sell fee, STCG (20%) / LTCG (12.5% above ₹1.25L) | Flat 30% VDA tax + 1% TDS (Sec 194S) | Hurdle gate must clear drag *before* any non-stop rotation |

---

## 3. Strategy Specification (Locked Baseline)

### 3.1 Global Parameter Budget (Anti-Overfitting Cap: 8 Knobs)
1. `TREND_LONG = 200` (long-term trend anchor)
2. `TREND_MED = 50` (medium-term trend / breadth reference)
3. `VOL_WIN = 20` (ATR / short-range volatility window)
4. `HYSTERESIS = 2w` (consecutive weekly closes required for standard regime flip)
5. `BASE_ATR_MULT = 2.0` (fixed stop ratios: `1.0x` Tactical, `1.5x` Core, `1.75x` Crypto)
6. `VCP_RATIO = 0.75` (volatility contraction ceiling: $\text{ATR}_{10} / \text{ATR}_{50} \le 0.75$)
7. `HURDLE_BUF = 1.5%` (extra edge required above friction for non-stop swaps)
8. `MAX_EXT = 1.5` (max ATR extension above breakout pivot to prevent chasing)

### 3.2 Layer 1 — Dual-Clock Regime Radars (v2.1)
* **Clock:** Sunday evening evaluation on finalized closes (zero look-ahead).
* **NSE Radar:** Combines market breadth ($B_{50}, B_{200}$), India VIX 252-day percentile, and winsorized turnover-normalized institutional flow impulse into `EXPANSION` (`1.00`), `CHOP` (`0.50`), or `STRESS` (`0.25`).
  * **Breadth-gated VIX rule (v2.1):** When breadth is broken ($B_w = -1$), calm VIX is capped at `0` so it cannot inflate the score to bullish—eliminates "quiet bear market" blind spots (validated against Jan–Feb 2025).
  * **Overrides:** Cliff Defense (immediate Stress on unanimous $-3$ breakdown); Breadth-Thrust Re-Entry ($+25\text{pp}$ 15-day $B_{50}$ surge + non-negative flow z-score) to escape V-shaped cash drag (validated against Mar–May 2020).
* **Crypto Radar:** Combines BTC trend structure ($\text{SMA}_{50}, \text{SMA}_{200}$), 30-day global stablecoin supply momentum, and adaptive 7-day perpetual funding-rate crowding into `EXPANSION` (`1.00`), `CHOP` (`0.50`), or `STRESS` (`0.00`).
  * **Decoupled Hard Macro Veto (v2.0):** Triggers `STRESS` automatically on 2 consecutive weekly closes below $\text{SMA}_{200}$ or a single close $>7\%$ below $\text{SMA}_{200}$, regardless of stablecoin supply growth (validated against Jan 2022 Crypto Winter).

### 3.3 Layer 2 — Barbell Sleeves & Scoring (v2.1)
* **NSE Core Compounders (45% target):** Quarterly PIT quality filter ($\text{ROE} \ge 12\%$, positive OCF / non-negative financial EPS) + excess-return volatility-adjusted momentum with an $18\%$ volatility floor, 63-day circuit-hit filter ($\le 5$ days), sector cap (max 2 per sector), and 60% ticket share-price cap.
* **NSE Tactical Alpha (20% target, Expansion-only):** Volatility contraction ($\text{ATR}_{10}/\text{ATR}_{50} \le 0.75$) + 20-day high breakout + delivery-quantity surge ($\ge 1.8\times$) + top-35% weekly closing range + positive 63-day sector RS + anti-chase extension cap ($\le 1.5\times \text{ATR}_{20}$).
* **Crypto Macro Core (20% target):** Permanent BTC anchor ($\ge 50\%$) + high-bar satellite selection ($Q_{\text{crp}} \ge +0.50$ risk-adjusted outperformance vs. BTC) to avoid tax-inefficient churn.
* **Yield Reserve (15% baseline):** Dual-rail design—80% INR Liquid ETF (`LIQUIDCASE` / `LIQUIDBEES`) for instant NSE settlement + 20% Fast Bank FD rail for zero-lag Crypto recovery deployment.

### 3.4 Friction & Tax Hurdle Gate
* Hard stop-losses (standing broker GTT stops) and Hard Macro Vetoes **always** bypass the gate (survival > tax optimization).
* Non-stop rotations must clear estimated tax drag, slippage, fixed ₹21.24 DP fee drag, and `HURDLE_BUF` ($1.5\%$).
* **LTCG Grace Window:** Profitable NSE lots held between **335 and 364 days** pause discretionary rank exits until Day 365.

---

## 4. Dynamic Inflow Router & Cash Deployment (v2.0)

* **Effective Targets:** Scale risk sleeves by regime multipliers; cap discretionary Chop reserve at `35%` while allowing uncapped Stress accumulation; never breach the `5%` hard floor.
* **Scale-Aware Routing (`MIN_TICKET = ₹5,000`):**
  * **Mode A — Greedy Single-Ticket Routing (inflows $< \text{₹}10,000$):** Routes 100% of the ticket to the highest-deficit sleeve using deterministic tie-breaks (`nse_core` → `crypto_core` → `yield_reserve` → `nse_tact`).
  * **Mode B — Proportional Multi-Ticket Routing (inflows $\ge \text{₹}15,000$):** Distributes proportionally across positive-deficit sleeves clearing `MIN_TICKET`.
* **State Machines & Execution Buffers:**
  * `CASH_DUST`: Carries unspent integer-share leftovers into the next payday ticket.
  * `WINDFALL_QUEUE`: Caps lump-sum deployment velocity at $\max(2 C_{\text{base}}, 12\% V_{\text{tot}})$; streams excess gently or accelerates into confirmed crash recoveries.
  * **Stateful Tranche Ramp (`25% / 35% / 40%`):** Probe-weighted recovery deployment (`-12%` probe stop on Tranche 1), dead-cat abort switch, 8-week post-abort double-dip cooldown, and 75% NSE / 25% Crypto proportional reserve draw caps.
  * **Hard Monday Limit Ceiling:** Never chase Monday gap-ups ($+3\%$ max Core / $+2\%$ max Tactical); cancel Wednesday 3:15 PM if unfilled.

---

## 5. Codebase Architecture & Contracts (5 Modules)

| Module | Files | Owns | Key Guardrail | Hot-Swap Upgrade Path |
| :--- | :--- | :--- | :--- | :--- |
| **A. Ingestion** | `src/ingest/*` | Fetchers, ISIN/split normalization, macro/FII-DII, Parquet writes | Raw immutable landing zone, `DATE1` holiday guard, per-scrip quarantine | Paid NSE/tick vendor or broker API |
| **B. Signal Kernel** | `src/engine/regime_radar.py`, `alpha_scorer.py`, `feature_builder.py` | Pure regime, alpha scoring & Polars PIT feature pipelines | Strict `as_of_date` slicing, `join_asof(filing_date <= trade_date)`, zero I/O | New factor/ML ranker behind `SignalEngine` |
| **C. Router & Gate** | `src/engine/inflow_router.py`, `tax_hurdle.py` | Inflow routing, dust/windfall queues, 25/35/40 FSM, tax hurdle | Idempotent `event_id`, frozen dataclasses, LTCG grace lock | Custom tranche schedule or tax policy |
| **D. Tax Ledger** | `src/accounting/tax_ledger.py` | SQLite persistence, FIFO lots, FY Apr–Mar rollups, Shadow SIP | Capital conservation assertion + VDA zero-loss-offset rule | Postgres / CA export adapter |
| **E. Clock & Harness** | `src/backtest/*`, `src/desk/sunday_scan.py`, `src/cli.py` | Shared `DeskOrchestrator`, walk-forward, ±20% sweep, Sunday CLI | Identical pure functions in backtest & paper (zero code drift) | Broker GTT sync or dashboard UI |

**Storage Split:** `data/raw/` (immutable) → `data/silver/*.parquet` (fast Polars scans) → `data/ledger/quant_desk.db` (8 ACID tables: `processed_events`, `regime_state`, `tranche_state`, `cash_ledger`, `tax_lots_fifo`, `realized_tax_events`, `fy_tax_summary`, `shadow_benchmark_ledger`).

---

## 6. Build, Verification & Paper-Trading Runbook

1. **Install & Run Offline Tests:**
   ```bash
   pip install -e ".[dev]"
   pytest -v
   ```
2. **Backfill Market Data:**
   ```bash
   quant-desk backfill --start 2024-01-01 --end 2026-12-13
   ```
3. **Run Stage 4 Walk-Forward & ±20% Stress Gates:**
   ```bash
   quant-desk backtest --start 2025-01-01 --end 2026-12-13 --walk-forward --reset-db
   quant-desk stress-test --start 2025-01-01 --end 2026-12-13
   ```
4. **Weekly 20-Minute Paper Desk:**
   * **Sunday Evening:** `quant-desk sunday-scan --sync-first --commit-state` → review `reports/sunday_YYYY-MM-DD.md`.
   * **Monday Morning:** Place limit orders (strictly $\le$ `MAX LIMIT`) and standing broker GTT stops; log fills via `quant-desk log-fill ...`.
   * **Paper Audit Gate:** Run 8–12+ live paper weeks benchmarked against the Shadow SIP before deploying live capital.

---

## 7. Architectural Decision Log (ADRs — What We Chose & Why)

| ID | Decision | Why We Chose It | Rejected Alternative & Why |
| :--- | :--- | :--- | :--- |
| **ADR-001** | Manual/paper weekly desk (no HFT/auto-execution) | Preserves human auditability, avoids API/latency arms race | Autonomous intraday bot — high operational/slippage risk |
| **ADR-002** | Four-layer hybrid + inflow routing | Rebalances mostly via cash; respects asymmetric tax physics | Pure equal-weight SIP or single ML price predictor |
| **ADR-003** | Breadth-gated VIX (`v2.1`) & decoupled Crypto veto | Caught low-VIX NSE mid-cap grind & 2022 crypto bear traps | Raw VIX/stablecoin gates — failed dry-run stress tests |
| **ADR-004** | `25/35/40` stateful tranches + `cash_dust` + windfall queue | Stops W-shaped double-dip whipsaws, gap chases, dust drag | Stateless `33/33/33` lump routing — vulnerable to gaps/dumps |
| **ADR-005** | Parquet + SQLite split with shared B/C/D kernel | Fast scans + ACID tax lots + zero backtest/live drift | All-in-one CSV/pandas script — brittle & bug-prone |
| **ADR-006** | `curl_cffi` behind `HttpFetcher` + raw archive + quarantine | Prevents Akamai timeouts; isolates single-scrip NSE anomalies | Direct `requests` parsing — fragile on NSE holidays/bad rows |
| **ADR-007** | Pure-function Module B with historical regression tests | Locks Mar 2020, 2022 Winter, Jan 2025 behaviors permanently | Stateful indicator scripts — hard to test & prone to look-ahead |
| **ADR-008** | Pure `step_tranche_fsm` + `evaluate_tax_hurdle` in Module C | Guarantees identical routing between backtest and live desk | Mutating DB state inside router — breaks deterministic replay |
| **ADR-009** | Unified `DeskOrchestrator.evaluate_week` in Module E | Eliminates backtest-to-live code divergence | Separate backtester and live scanner scripts |
| **ADR-010** | Polars `join_asof` PIT fundamentals + nominal INR rescaling | Zero fundamental look-ahead; exact ₹5,000 small-ticket sizing | Unadjusted prices or quarter-end joins — leaks future data |
| **ADR-011** | Unified stdlib CLI (`src/cli.py`) with YAML config hashing | Single `quant-desk` interface + reproducible `params_hash` | Ad-hoc scripts per task — inconsistent flags & state drift |
| **ADR-012** | `pyproject.toml` + `LIQUIDBEES.NS` pre-2024 fallback | Clean editable install + unbroken 2018–2026 reserve history | Hardcoding `LIQUIDCASE.NS` — breaks pre-2024 backtests |

---

## 8. Milestone Status & Open Checkpoints

* **Build Status:**
  * Contracts + Configs (`src/contracts.py`, `config/*.yaml`) — **Complete**
  * Module D (`src/accounting/tax_ledger.py` + tests) — **Complete**
  * Module A (`src/ingest/*` + tests) — **Complete**
  * Module B (`src/engine/regime_radar.py`, `alpha_scorer.py`, `feature_builder.py` + tests) — **Complete**
  * Module C (`src/engine/inflow_router.py`, `tax_hurdle.py` + tests) — **Complete**
  * Module E (`src/backtest/*`, `src/desk/sunday_scan.py`, `src/cli.py` + tests) — **Complete**
  * Packaging (`pyproject.toml`) — **Complete**
* **Before Live Capital Deployment:**
  1. Confirm active-FY statutory tax rates, cess, LTCG exemption, and VDA/TDS rules in `config/universe_rules.yaml` with a qualified CA.
  2. Pass Stage 4 out-of-sample walk-forward + ±20% parameter stress tests on real historical data.
  3. Complete 8–12+ weeks of live Sunday paper-trading against the Shadow SIP benchmark.