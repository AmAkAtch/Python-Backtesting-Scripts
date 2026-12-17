from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path
from typing import Any

from src.contracts import FillEvent, TaxLedgerRepository

DDL_STATEMENTS = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS processed_events (
    event_id           TEXT PRIMARY KEY,
    processed_at       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS regime_state (
    week_end_date      TEXT PRIMARY KEY,
    nse_breadth_score  INTEGER NOT NULL,
    nse_vix_eff_score  INTEGER NOT NULL,
    nse_flow_score     INTEGER NOT NULL,
    nse_state          TEXT NOT NULL CHECK (nse_state IN ('EXPANSION', 'CHOP', 'STRESS')),
    nse_multiplier     REAL NOT NULL,
    nse_pending_state  TEXT,
    nse_breadth_thrust INTEGER NOT NULL DEFAULT 0,
    crp_trend_score    INTEGER NOT NULL,
    crp_liq_score      INTEGER NOT NULL,
    crp_fund_score     INTEGER NOT NULL,
    crp_state          TEXT NOT NULL CHECK (crp_state IN ('EXPANSION', 'CHOP', 'STRESS')),
    crp_multiplier     REAL NOT NULL,
    crp_macro_veto     INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS tranche_state (
    market             TEXT PRIMARY KEY CHECK (market IN ('NSE', 'CRYPTO')),
    campaign_status    TEXT NOT NULL CHECK (campaign_status IN ('IDLE', 'T1_ACTIVE', 'T2_ACTIVE', 'COOLDOWN')),
    tranche1_date      TEXT,
    tranche1_ref_low   REAL,
    tranche2_date      TEXT,
    aborted_date       TEXT,
    aborted_index_high REAL
);

CREATE TABLE IF NOT EXISTS cash_ledger (
    entry_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id           TEXT NOT NULL UNIQUE,
    event_date         TEXT NOT NULL,
    bucket             TEXT NOT NULL CHECK (bucket IN (
                           'EXTERNAL_INFLOW', 'RESERVE_YIELD', 'MANUAL_WALLET_RECON',
                           'CASH_DUST', 'WINDFALL_QUEUE', 'RAIL_LIQUIDCASE', 'RAIL_BANK_FD'
                       )),
    delta_inr          REAL NOT NULL,
    balance_after_inr  REAL NOT NULL,
    ref_note           TEXT
);

CREATE TABLE IF NOT EXISTS tax_lots_fifo (
    lot_id             INTEGER PRIMARY KEY AUTOINCREMENT,
    sleeve             TEXT NOT NULL,
    asset_class        TEXT NOT NULL CHECK (asset_class IN ('NSE_EQ', 'CRYPTO_VDA', 'INR_LIQUID')),
    isin_or_pair       TEXT NOT NULL,
    symbol             TEXT NOT NULL,
    buy_date           TEXT NOT NULL,
    qty_original       REAL NOT NULL CHECK (qty_original > 0),
    qty_remaining      REAL NOT NULL CHECK (qty_remaining >= 0),
    unit_cost_inr      REAL NOT NULL CHECK (unit_cost_inr >= 0),
    buy_fx_usdinr      REAL,
    is_tranche1_probe  INTEGER NOT NULL DEFAULT 0,
    peak_price_inr     REAL NOT NULL,
    active_stop_inr    REAL NOT NULL,
    status             TEXT NOT NULL CHECK (status IN ('OPEN', 'CLOSED'))
);

CREATE INDEX IF NOT EXISTS idx_lots_fifo_lookup
    ON tax_lots_fifo (sleeve, isin_or_pair, status, buy_date, lot_id);

CREATE TABLE IF NOT EXISTS realized_tax_events (
    event_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    fill_event_id      TEXT NOT NULL,
    indian_fy          TEXT NOT NULL,
    sell_date          TEXT NOT NULL,
    lot_id             INTEGER NOT NULL REFERENCES tax_lots_fifo(lot_id),
    asset_class        TEXT NOT NULL,
    symbol             TEXT NOT NULL,
    qty_sold           REAL NOT NULL CHECK (qty_sold > 0),
    holding_days       INTEGER NOT NULL CHECK (holding_days >= 0),
    gross_proceeds_inr REAL NOT NULL,
    cost_basis_inr     REAL NOT NULL,
    direct_charges_inr REAL NOT NULL,
    realized_pnl_inr   REAL NOT NULL,
    tax_bucket         TEXT NOT NULL CHECK (tax_bucket IN ('NSE_STCG', 'NSE_LTCG', 'VDA_30', 'SLAB')),
    tds_deducted_inr   REAL NOT NULL DEFAULT 0.0,
    est_tax_inr        REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS fy_tax_summary (
    indian_fy              TEXT PRIMARY KEY,
    nse_stcg_net_inr       REAL NOT NULL DEFAULT 0.0,
    nse_ltcg_net_inr       REAL NOT NULL DEFAULT 0.0,
    nse_stcl_carryfwd_inr  REAL NOT NULL DEFAULT 0.0,
    nse_ltcl_carryfwd_inr  REAL NOT NULL DEFAULT 0.0,
    vda_taxable_gains_inr  REAL NOT NULL DEFAULT 0.0,
    vda_unusable_loss_inr  REAL NOT NULL DEFAULT 0.0,
    vda_tds_credit_inr     REAL NOT NULL DEFAULT 0.0,
    total_est_tax_inr      REAL NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS shadow_benchmark_ledger (
    trade_date         TEXT PRIMARY KEY,
    inflow_inr         REAL NOT NULL,
    nifty500_units     REAL NOT NULL,
    btc_units          REAL NOT NULL,
    shadow_nav_inr     REAL NOT NULL,
    hybrid_nav_inr     REAL NOT NULL,
    net_alpha_bps      REAL NOT NULL
);
"""


def get_indian_fy(iso_date: str) -> str:
    """Return Indian Financial Year string (Apr 1 - Mar 31), e.g. 'FY2026-27'."""
    d = date.fromisoformat(iso_date)
    start_year = d.year if d.month >= 4 else d.year - 1
    end_year_short = (start_year + 1) % 100
    return f"FY{start_year}-{end_year_short:02d}"


class SQLiteTaxLedger(TaxLedgerRepository):
    """ACID SQLite repository implementing FIFO lot matching & Indian FY tax rules."""

    def __init__(
        self,
        db_path: str | Path,
        ltcg_threshold_days: int = 365,
        stcg_rate: float = 0.20,
        ltcg_rate: float = 0.125,
        ltcg_exemption_inr: float = 125_000.0,
        vda_tax_rate: float = 0.30,
        slab_rate: float = 0.30,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.ltcg_threshold_days = ltcg_threshold_days
        self.stcg_rate = stcg_rate
        self.ltcg_rate = ltcg_rate
        self.ltcg_exemption_inr = ltcg_exemption_inr
        self.vda_tax_rate = vda_tax_rate
        self.slab_rate = slab_rate

        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(DDL_STATEMENTS)
        self._seed_tranche_rows()

    def _seed_tranche_rows(self) -> None:
        with self.conn:
            for market in ("NSE", "CRYPTO"):
                self.conn.execute(
                    """
                    INSERT OR IGNORE INTO tranche_state (market, campaign_status)
                    VALUES (?, 'IDLE')
                    """,
                    (market,),
                )

    def close(self) -> None:
        self.conn.close()

    def record_cash_movement(
        self,
        event_id: str,
        event_date: str,
        bucket: str,
        delta_inr: float,
        ref_note: str = "",        
    ) -> None:
        """Idempotently record cash movements across dust, windfall, and reserve rails."""

        if bucket not in ("EXTERNAL_INFLOW", "RESERVE_YIELD", "MANUAL_WALLET_RECON") and new_bal < -1e-6:
                raise ValueError(f"Negative balance ({new_bal}) disallowed for bucket {bucket}")

        with self.conn:
            if self._is_processed(event_id):
                return
            row = self.conn.execute(
                """
                SELECT balance_after_inr FROM cash_ledger
                WHERE bucket = ? ORDER BY entry_id DESC LIMIT 1
                """,
                (bucket,),
            ).fetchone()
            prev_bal = float(row["balance_after_inr"]) if row else 0.0
            new_bal = round(prev_bal + delta_inr, 6)
            if bucket != "EXTERNAL_INFLOW" and new_bal < -1e-6:
                raise ValueError(f"Negative balance ({new_bal}) disallowed for bucket {bucket}")

            self.conn.execute(
                """
                INSERT INTO cash_ledger (event_id, event_date, bucket, delta_inr, balance_after_inr, ref_note)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (event_id, event_date, bucket, delta_inr, new_bal, ref_note),
            )
            self._mark_processed(event_id, event_date)

    def get_bucket_balance(self, bucket: str) -> float:
        row = self.conn.execute(
            """
            SELECT balance_after_inr FROM cash_ledger
            WHERE bucket = ? ORDER BY entry_id DESC LIMIT 1
            """,
            (bucket,),
        ).fetchone()
        return float(row["balance_after_inr"]) if row else 0.0

    def record_fill(
        self,
        fill: FillEvent,
        initial_stop_inr: float | None = None,
    ) -> None:
        """Record a BUY or SELL fill using strict FIFO matching & Indian FY tax rules."""
        if fill.qty <= 0 or fill.price_inr < 0:
            raise ValueError("Fill qty must be > 0 and price_inr >= 0")

        with self.conn:
            if self._is_processed(fill.event_id):
                return

            if fill.side == "BUY":
                self._apply_buy(fill, initial_stop_inr=initial_stop_inr)
            elif fill.side == "SELL":
                self._apply_sell_fifo(fill)
            else:
                raise ValueError(f"Unsupported fill side: {fill.side}")

            self._mark_processed(fill.event_id, fill.fill_date)

    def _apply_buy(self, fill: FillEvent, initial_stop_inr: float | None) -> None:
        # Capitalize buy-side charges into unit cost basis (standard tax accounting)
        total_outlay = (fill.qty * fill.price_inr) + fill.direct_charges_inr
        unit_cost = total_outlay / fill.qty
        stop_level = initial_stop_inr if initial_stop_inr is not None else round(fill.price_inr * 0.80, 4)

        self.conn.execute(
            """
            INSERT INTO tax_lots_fifo (
                sleeve, asset_class, isin_or_pair, symbol, buy_date,
                qty_original, qty_remaining, unit_cost_inr, buy_fx_usdinr,
                is_tranche1_probe, peak_price_inr, active_stop_inr, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN')
            """,
            (
                fill.sleeve,
                fill.asset_class,
                fill.isin_or_pair,
                fill.symbol,
                fill.fill_date,
                fill.qty,
                fill.qty,
                unit_cost,
                fill.fx_usdinr,
                int(fill.is_tranche1_probe),
                fill.price_inr,
                stop_level,
            ),
        )

    def _apply_sell_fifo(self, fill: FillEvent) -> None:
        open_lots = self.conn.execute(
            """
            SELECT * FROM tax_lots_fifo
            WHERE sleeve = ? AND isin_or_pair = ? AND status = 'OPEN' AND qty_remaining > 1e-12
            ORDER BY buy_date ASC, lot_id ASC
            """,
            (fill.sleeve, fill.isin_or_pair),
        ).fetchall()

        available_qty = sum(float(r["qty_remaining"]) for r in open_lots)
        if available_qty + 1e-9 < fill.qty:
            raise ValueError(
                f"Insufficient open FIFO quantity for {fill.symbol} ({fill.sleeve}): "
                f"requested={fill.qty}, available={available_qty}"
            )

        qty_to_match = fill.qty
        sell_dt = date.fromisoformat(fill.fill_date)
        indian_fy = get_indian_fy(fill.fill_date)
        affected_fys: set[str] = {indian_fy}

        for lot in open_lots:
            if qty_to_match <= 1e-12:
                break

            lot_rem = float(lot["qty_remaining"])
            matched_qty = min(lot_rem, qty_to_match)
            share_ratio = matched_qty / fill.qty

            holding_days = (sell_dt - date.fromisoformat(lot["buy_date"])).days
            if holding_days < 0:
                raise ValueError(f"Sell date {fill.fill_date} precedes lot buy_date {lot['buy_date']}")

            gross_proceeds = matched_qty * fill.price_inr
            cost_basis = matched_qty * float(lot["unit_cost_inr"])
            alloc_charges = fill.direct_charges_inr * share_ratio
            alloc_tds = fill.tds_deducted_inr * share_ratio
            realized_pnl = gross_proceeds - cost_basis - alloc_charges

            tax_bucket, est_tax = self._classify_and_estimate_lot_tax(
                asset_class=lot["asset_class"],
                holding_days=holding_days,
                realized_pnl=realized_pnl,
            )

            self.conn.execute(
                """
                INSERT INTO realized_tax_events (
                    fill_event_id, indian_fy, sell_date, lot_id, asset_class, symbol,
                    qty_sold, holding_days, gross_proceeds_inr, cost_basis_inr,
                    direct_charges_inr, realized_pnl_inr, tax_bucket, tds_deducted_inr, est_tax_inr
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fill.event_id,
                    indian_fy,
                    fill.fill_date,
                    int(lot["lot_id"]),
                    lot["asset_class"],
                    lot["symbol"],
                    matched_qty,
                    holding_days,
                    gross_proceeds,
                    cost_basis,
                    alloc_charges,
                    realized_pnl,
                    tax_bucket,
                    alloc_tds,
                    est_tax,
                ),
            )

            new_rem = round(lot_rem - matched_qty, 12)
            new_status = "CLOSED" if new_rem <= 1e-12 else "OPEN"
            self.conn.execute(
                """
                UPDATE tax_lots_fifo
                SET qty_remaining = ?, status = ?
                WHERE lot_id = ?
                """,
                (max(0.0, new_rem), new_status, int(lot["lot_id"])),
            )
            qty_to_match = round(qty_to_match - matched_qty, 12)

        for fy in affected_fys:
            self._recompute_fy_summary(fy)

    def _classify_and_estimate_lot_tax(
        self,
        asset_class: str,
        holding_days: int,
        realized_pnl: float,
    ) -> tuple[str, float]:
        if asset_class == "CRYPTO_VDA":
            # Sec 115BBH: 30% flat on positive gains; losses cannot offset any other gain
            tax = max(0.0, realized_pnl) * self.vda_tax_rate
            return "VDA_30", tax

        if asset_class == "NSE_EQ":
            if holding_days >= self.ltcg_threshold_days:
                return "NSE_LTCG", max(0.0, realized_pnl) * self.ltcg_rate
            return "NSE_STCG", max(0.0, realized_pnl) * self.stcg_rate

        # Liquid ETF / debt-taxed bucket modeled at marginal slab rate
        return "SLAB", max(0.0, realized_pnl) * self.slab_rate

    def _recompute_fy_summary(self, indian_fy: str) -> None:
        """Roll up realized events for an Indian FY applying loss offsets & ₹1.25L LTCG exemption."""
        rows = self.conn.execute(
            """
            SELECT tax_bucket, realized_pnl_inr, tds_deducted_inr
            FROM realized_tax_events
            WHERE indian_fy = ?
            """,
            (indian_fy,),
        ).fetchall()

        stcg_net = 0.0
        ltcg_net = 0.0
        slab_net = 0.0
        vda_gains = 0.0
        vda_unusable_loss = 0.0
        vda_tds = 0.0

        for r in rows:
            bucket = r["tax_bucket"]
            pnl = float(r["realized_pnl_inr"])
            tds = float(r["tds_deducted_inr"])
            vda_tds += tds

            if bucket == "NSE_STCG":
                stcg_net += pnl
            elif bucket == "NSE_LTCG":
                ltcg_net += pnl
            elif bucket == "SLAB":
                slab_net += pnl
            elif bucket == "VDA_30":
                if pnl > 0:
                    vda_gains += pnl
                else:
                    vda_unusable_loss += abs(pnl)

        # Intra-FY offset: STCL can offset LTCG if LTCG is positive
        adj_stcg = stcg_net
        adj_ltcg = ltcg_net
        if adj_stcg < 0 and adj_ltcg > 0:
            offset = min(abs(adj_stcg), adj_ltcg)
            adj_stcg += offset
            adj_ltcg -= offset

        stcl_carry = abs(adj_stcg) if adj_stcg < 0 else 0.0
        ltcl_carry = abs(adj_ltcg) if adj_ltcg < 0 else 0.0

        tax_stcg = max(0.0, adj_stcg) * self.stcg_rate
        tax_ltcg = max(0.0, adj_ltcg - self.ltcg_exemption_inr) * self.ltcg_rate
        tax_slab = max(0.0, slab_net) * self.slab_rate
        tax_vda = vda_gains * self.vda_tax_rate
        total_tax = tax_stcg + tax_ltcg + tax_slab + tax_vda

        self.conn.execute(
            """
            INSERT INTO fy_tax_summary (
                indian_fy, nse_stcg_net_inr, nse_ltcg_net_inr,
                nse_stcl_carryfwd_inr, nse_ltcl_carryfwd_inr,
                vda_taxable_gains_inr, vda_unusable_loss_inr,
                vda_tds_credit_inr, total_est_tax_inr
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(indian_fy) DO UPDATE SET
                nse_stcg_net_inr = excluded.nse_stcg_net_inr,
                nse_ltcg_net_inr = excluded.nse_ltcg_net_inr,
                nse_stcl_carryfwd_inr = excluded.nse_stcl_carryfwd_inr,
                nse_ltcl_carryfwd_inr = excluded.nse_ltcl_carryfwd_inr,
                vda_taxable_gains_inr = excluded.vda_taxable_gains_inr,
                vda_unusable_loss_inr = excluded.vda_unusable_loss_inr,
                vda_tds_credit_inr = excluded.vda_tds_credit_inr,
                total_est_tax_inr = excluded.total_est_tax_inr
            """,
            (
                indian_fy,
                stcg_net,
                ltcg_net,
                stcl_carry,
                ltcl_carry,
                vda_gains,
                vda_unusable_loss,
                vda_tds,
                total_tax,
            ),
        )

    def get_fy_tax_summary(self, indian_fy: str) -> dict[str, Any]:
        row = self.conn.execute(
            "SELECT * FROM fy_tax_summary WHERE indian_fy = ?",
            (indian_fy,),
        ).fetchone()
        return dict(row) if row else {}

    def verify_conservation_invariant(self, tolerance_inr: float = 1.0) -> bool:
        """
        Verify capital conservation:
        External Inflows + Net Realized Trading PnL == Open Lots Cost Basis + Active Cash Buckets.
        """
        ext_inflow = self.get_bucket_balance("EXTERNAL_INFLOW")
        res_yield = self.get_bucket_balance("RESERVE_YIELD")
        wallet_recon = self.get_bucket_balance("MANUAL_WALLET_RECON")
        active_cash = sum(
            self.get_bucket_balance(b)
            for b in ("CASH_DUST", "WINDFALL_QUEUE", "RAIL_LIQUIDCASE", "RAIL_BANK_FD")
        )
        open_cost_row = self.conn.execute(
            "SELECT COALESCE(SUM(qty_remaining * unit_cost_inr), 0.0) AS c FROM tax_lots_fifo WHERE status = 'OPEN'"
        ).fetchone()
        open_cost = float(open_cost_row["c"])

        realized_row = self.conn.execute(
            "SELECT COALESCE(SUM(realized_pnl_inr), 0.0) AS pnl FROM realized_tax_events"
        ).fetchone()
        realized_pnl = float(realized_row["pnl"])

        expected_capital = ext_inflow + res_yield + wallet_recon + realized_pnl
        observed_capital = open_cost + active_cash
        return abs(expected_capital - observed_capital) <= tolerance_inr

    def _is_processed(self, event_id: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM processed_events WHERE event_id = ?",
            (event_id,),
        ).fetchone()
        return row is not None

    def _mark_processed(self, event_id: str, processed_at: str) -> None:
        self.conn.execute(
            "INSERT INTO processed_events (event_id, processed_at) VALUES (?, ?)",
            (event_id, processed_at),
        )