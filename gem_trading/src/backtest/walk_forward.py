from __future__ import annotations

import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

from src.backtest.simulator import BacktestReport, BacktestSimulator, StrategyConfig, WeeklyMarketFrame


@dataclass(frozen=True)
class StressTestResult:
    label: str
    report: BacktestReport
    passed_survival_gate: bool


def passes_stage4_gate(report: BacktestReport, max_allowed_dd_pct: float = 25.0) -> bool:
    """Stage 4 Go/No-Go Gate from QUANT_DESK_CODEX.md."""
    return (
        report.conservation_ok
        and report.net_alpha_xirr_pct > 0.0
        and report.max_drawdown_pct <= max_allowed_dd_pct
    )


def run_walk_forward_slices(
    frames: list[WeeklyMarketFrame],
    window_weeks: int = 104,
    step_weeks: int = 52,
    cfg: StrategyConfig | None = None,
) -> list[StressTestResult]:
    """Evaluate rolling out-of-sample windows (e.g., 2-year windows stepped annually)."""
    results: list[StressTestResult] = []
    if len(frames) < window_weeks:
        window_weeks = len(frames)

    with tempfile.TemporaryDirectory() as tmpdir:
        start = 0
        idx = 0
        while start + window_weeks <= len(frames):
            chunk = frames[start : start + window_weeks]
            db_file = Path(tmpdir) / f"wf_{idx}.db"
            sim = BacktestSimulator(db_file, cfg=cfg)
            rep = sim.run(chunk)
            sim.ledger.close()
            label = f"OOS_{chunk[0].week_end_date}_to_{chunk[-1].week_end_date}"
            results.append(StressTestResult(label=label, report=rep, passed_survival_gate=passes_stage4_gate(rep)))
            start += step_weeks
            idx += 1
    return results


def run_parameter_sensitivity_suite(
    frames: list[WeeklyMarketFrame],
    base_cfg: StrategyConfig | None = None,
    shock_pct: float = 0.20,
) -> list[StressTestResult]:
    """
    Perturb locked continuous knobs by ±20% (and hysteresis ±1w).
    If alpha collapses on a minor shift, the strategy is overfit and rejected.
    """
    cfg = base_cfg or StrategyConfig()
    variants: list[tuple[str, StrategyConfig]] = [
        ("BASE_LOCKED", cfg),
        ("ATR_MULT_-20%", replace(cfg, base_atr_mult=round(cfg.base_atr_mult * (1 - shock_pct), 2))),
        ("ATR_MULT_+20%", replace(cfg, base_atr_mult=round(cfg.base_atr_mult * (1 + shock_pct), 2))),
        ("VCP_RATIO_-20%", replace(cfg, vcp_ratio_max=round(cfg.vcp_ratio_max * (1 - shock_pct), 2))),
        ("VCP_RATIO_+20%", replace(cfg, vcp_ratio_max=round(cfg.vcp_ratio_max * (1 + shock_pct), 2))),
        ("MAX_EXT_-20%", replace(cfg, max_ext_atr=round(cfg.max_ext_atr * (1 - shock_pct), 2))),
        ("MAX_EXT_+20%", replace(cfg, max_ext_atr=round(cfg.max_ext_atr * (1 + shock_pct), 2))),
        ("HURDLE_BUF_-20%", replace(cfg, hurdle_buffer_pct=round(cfg.hurdle_buffer_pct * (1 - shock_pct), 2))),
        ("HURDLE_BUF_+20%", replace(cfg, hurdle_buffer_pct=round(cfg.hurdle_buffer_pct * (1 + shock_pct), 2))),
        ("HYSTERESIS_1W", replace(cfg, hysteresis_weeks=1)),
        ("HYSTERESIS_3W", replace(cfg, hysteresis_weeks=3)),
    ]

    results: list[StressTestResult] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for i, (label, v_cfg) in enumerate(variants):
            sim = BacktestSimulator(Path(tmpdir) / f"sens_{i}.db", cfg=v_cfg)
            rep = sim.run(frames)
            sim.ledger.close()
            results.append(StressTestResult(label=label, report=rep, passed_survival_gate=passes_stage4_gate(rep)))
    return results