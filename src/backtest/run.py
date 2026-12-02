"""CLI for the stock backtest.

Search rounds use `backtest` without `--final`. `--final` prints the locked
test window and is the confirmation read.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.backtest.accept import decide
from src.backtest.constants import PREFERRED_WINDOWS, REPO_ROOT, WARMUP_TRADING_DAYS
from src.backtest.data import download, load_market
from src.backtest.engine import BacktestResult, run_backtest
from src.backtest.ideas import REGISTRY, load_ideas
from src.backtest.market import Market
from src.backtest.metrics import WindowMetrics, summarize_window, window_slice
from src.backtest.serialize import write_payload
from src.backtest.strategies import CrossSectionalMomentum, EqualWeightMonthly


def resolve_windows(index: pd.DatetimeIndex) -> dict[str, tuple[pd.Timestamp, pd.Timestamp | None]]:
    """Pick score windows from the calendar only, never from returns."""
    index = pd.DatetimeIndex(pd.DatetimeIndex(index).unique()).sort_values()
    if len(index) <= WARMUP_TRADING_DAYS + 50:
        raise ValueError("not enough sessions to score")
    first = index.min()
    warmup_done = index[WARMUP_TRADING_DAYS]
    preferred_start = pd.Timestamp(PREFERRED_WINDOWS["train"][0])
    if first <= pd.Timestamp("2004-06-01") and warmup_done <= preferred_start:
        resolved: dict[str, tuple[pd.Timestamp, pd.Timestamp | None]] = {}
        for name, (start, end) in PREFERRED_WINDOWS.items():
            resolved[name] = (
                pd.Timestamp(start),
                None if end is None else pd.Timestamp(end),
            )
        return resolved
    usable = index[index >= warmup_done]
    cut1 = int(len(usable) * 0.50)
    cut2 = int(len(usable) * 0.80)
    return {
        "train": (pd.Timestamp(usable[0]), pd.Timestamp(usable[cut1])),
        "validation": (pd.Timestamp(usable[cut1]), pd.Timestamp(usable[cut2])),
        "test": (pd.Timestamp(usable[cut2]), None),
    }


def builtin(name: str):
    if name == "xsmom-12-1-top20":
        return CrossSectionalMomentum()
    if name == "ew-monthly":
        return EqualWeightMonthly()
    load_ideas()
    if name not in REGISTRY:
        known = ["xsmom-12-1-top20", "ew-monthly", *sorted(REGISTRY)]
        raise SystemExit(f"unknown strategy {name}. known: {known}")
    return REGISTRY[name]()


def _cash_return(market: Market) -> pd.Series:
    cash = market.cash
    valid = cash.notna() & cash.shift(1).notna() & (cash > 0) & (cash.shift(1) > 0)
    returns = cash.pct_change().where(valid, 0.0)
    return returns.replace([float("inf"), float("-inf")], 0.0).fillna(0.0)


def _spy_return(market: Market) -> pd.Series:
    spy = market.spy
    valid = spy.notna() & spy.shift(1).notna() & (spy > 0) & (spy.shift(1) > 0)
    returns = spy.pct_change().where(valid, 0.0)
    return returns.replace([float("inf"), float("-inf")], 0.0).fillna(0.0)


def score(
    result: BacktestResult,
    benchmark: BacktestResult,
    market: Market,
    windows: dict[str, tuple[pd.Timestamp, pd.Timestamp | None]],
    include_test: bool,
) -> dict[str, WindowMetrics]:
    spy = _spy_return(market)
    cash = _cash_return(market)
    names = ["train", "validation"]
    if include_test:
        names.append("test")
    out: dict[str, WindowMetrics] = {}
    for name in names:
        start, end = windows[name]
        out[name] = summarize_window(result, benchmark, spy, cash, start, end)
    return out


def _metrics_dict(metrics: WindowMetrics) -> dict:
    return {
        "n_days": metrics.n_days,
        "cagr": metrics.cagr,
        "vol": metrics.vol,
        "sharpe": metrics.sharpe,
        "max_dd": metrics.max_dd,
        "turnover": metrics.turnover,
        "active_sharpe": metrics.active_sharpe,
        "premium_mean_annual": metrics.premium_mean_annual,
        "selection_mean_annual": metrics.selection_mean_annual,
        "premium_t_monthly": metrics.premium_t_monthly,
        "selection_t_monthly": metrics.selection_t_monthly,
        "beta_ew": metrics.beta_ew,
        "alpha_ew_annual": metrics.alpha_ew_annual,
        "beta_spy": metrics.beta_spy,
        "alpha_spy_annual": metrics.alpha_spy_annual,
        "cost_drag_annual": metrics.cost_drag_annual,
        "yearly": {str(year): value for year, value in metrics.yearly.items()},
    }


def _fmt(value: float, digits: int = 3) -> str:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return "nan"
    return f"{value:.{digits}f}"


def print_table(scored: dict[str, WindowMetrics]) -> None:
    header = (
        f"{'window':<12} {'days':>6} {'CAGR':>8} {'Sharpe':>8} {'active':>8} "
        f"{'maxDD':>8} {'turn':>7} {'prem':>8} {'sel':>8} {'tPrem':>7} {'tSel':>7}"
    )
    print(header)
    for name, metrics in scored.items():
        print(
            f"{name:<12} {metrics.n_days:6d} {_fmt(metrics.cagr):>8} {_fmt(metrics.sharpe):>8} "
            f"{_fmt(metrics.active_sharpe):>8} {_fmt(metrics.max_dd):>8} {_fmt(metrics.turnover, 2):>7} "
            f"{_fmt(metrics.premium_mean_annual):>8} {_fmt(metrics.selection_mean_annual):>8} "
            f"{_fmt(metrics.premium_t_monthly, 2):>7} {_fmt(metrics.selection_t_monthly, 2):>7}"
        )


def write_plot(
    series: dict[str, pd.Series],
    path: Path,
    title: str,
    ylabel: str = "Growth of $1",
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    for name, values in series.items():
        equity = (1.0 + values.fillna(0.0)).cumprod()
        ax.plot(equity.index, equity.values, label=name, linewidth=1.4)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Date")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_strategy(name: str, include_test: bool, out_dir: Path) -> dict:
    market = load_market()
    windows = resolve_windows(market.prices.index)
    print("windows")
    for key, (start, end) in windows.items():
        print(f"  {key}: {start.date()} .. {end.date() if end is not None else 'end'}")
    print(
        f"prices {market.prices.index.min().date()} -> {market.prices.index.max().date()} "
        f"names={market.prices.shape[1]}"
    )
    strategy = builtin(name)
    benchmark = EqualWeightMonthly()
    result = run_backtest(market, strategy)
    bench = run_backtest(market, benchmark)
    for warning in result.warnings:
        print(f"warning: {warning}")
    scored = score(result, bench, market, windows, include_test=include_test)
    print(strategy.name, strategy.family, strategy.params)
    print_table(scored)

    start, end = windows["validation"]
    spy = window_slice(_spy_return(market), start, end)
    curves = {
        strategy.name: window_slice(result.net, start, end),
        "ew-monthly": window_slice(bench.net, start, end),
        "SPY": spy,
    }
    title = f"{strategy.name} validation growth of $1"
    if include_test:
        t0, t1 = windows["test"]
        curves = {
            strategy.name: window_slice(result.net, t0, t1),
            "ew-monthly": window_slice(bench.net, t0, t1),
            "SPY": window_slice(_spy_return(market), t0, t1),
        }
        title = f"{strategy.name} locked test growth of $1"
    plot_path = out_dir / f"{strategy.name}{'_test' if include_test else '_validation'}.png"
    write_plot(curves, plot_path, title)

    payload = {
        "name": strategy.name,
        "family": strategy.family,
        "params": strategy.params,
        "warnings": result.warnings,
        "windows": {
            key: [start.strftime("%Y-%m-%d"), None if end is None else end.strftime("%Y-%m-%d")]
            for key, (start, end) in windows.items()
        },
        "include_test": include_test,
        "metrics": {key: _metrics_dict(value) for key, value in scored.items()},
        "plot": str(plot_path),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "final" if include_test else "score"
    dest = out_dir / f"{strategy.name}_{suffix}.json"
    write_payload(dest, payload)
    print(f"wrote {dest}")
    return payload


def compare_payloads(champion: dict, candidate: dict) -> None:
    """Print the acceptance decision. Both payloads must omit nothing the rule needs."""
    def pack(blob: dict, window: str) -> WindowMetrics:
        raw = blob["metrics"][window]
        yearly = {int(year): value for year, value in raw["yearly"].items()}
        return WindowMetrics(
            n_days=raw["n_days"],
            cagr=raw["cagr"],
            vol=raw["vol"],
            sharpe=raw["sharpe"],
            max_dd=raw["max_dd"],
            turnover=raw["turnover"],
            active_sharpe=raw["active_sharpe"],
            premium_mean_annual=raw["premium_mean_annual"],
            selection_mean_annual=raw["selection_mean_annual"],
            premium_t_monthly=raw["premium_t_monthly"],
            selection_t_monthly=raw["selection_t_monthly"],
            yearly=yearly,
        )

    accepted, reasons = decide(
        pack(champion, "validation"),
        pack(champion, "train"),
        pack(candidate, "validation"),
        pack(candidate, "train"),
    )
    print("accepted" if accepted else "rejected")
    for reason in reasons:
        print(f"  {reason}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stock momentum backtest")
    parser.add_argument("command", choices=["download", "backtest", "compare"])
    parser.add_argument("--strategy", default="xsmom-12-1-top20")
    parser.add_argument("--champion", default="xsmom-12-1-top20")
    parser.add_argument("--final", action="store_true", help="include the locked test window")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "results" / "backtest"),
    )
    args = parser.parse_args()
    out_dir = Path(args.out)
    if args.command == "download":
        download(refresh=args.refresh)
        return
    if args.command == "compare":
        champ_path = out_dir / f"{args.champion}_score.json"
        cand_path = out_dir / f"{args.strategy}_score.json"
        compare_payloads(
            json.loads(champ_path.read_text()),
            json.loads(cand_path.read_text()),
        )
        return
    run_strategy(args.strategy, include_test=args.final, out_dir=out_dir)


if __name__ == "__main__":
    main()
