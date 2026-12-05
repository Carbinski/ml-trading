"""Frozen 12-1 rule on point-in-time S&P 500 membership.

The original book and the disjoint holdout both use today's listings. A name
that left the index, or stopped trading, is absent there. This run builds the
eligible set from the membership list that was current on each date, then
applies the same 12-1 rule. It does not change the US champion.

Membership is the fja05680 historical constituent file stored at
``data/backtest-pit/membership.csv``. A row is the full index on that date.
A date between rows keeps the previous row. Prices are Yahoo adjusted closes.
A file is kept only when its dates overlap that ticker's membership by at least
``MIN_OVERLAP_DAYS`` sessions, so a reused ticker that Yahoo now serves as a
different company is dropped. A short explicit rename map fills a few
same-company ticker changes whose old symbol no longer downloads.

Yahoo does not serve many dead tickers. Those names stay out, and the coverage
report counts them. That remainder is still survivorship bias.
"""

from __future__ import annotations

import json
import shutil
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backtest.constants import CASH, EXPERIMENT_ROOT, MARKET, TRADING_DAYS, cache_dir, results_dir
from backtest.data import _fetch, _read_series, fetch_end
from backtest.engine import run_backtest, series_return
from backtest.market import Market
from backtest.metrics import _cagr, _max_drawdown, _monthly, _tstat, summarize_window, window_slice
from backtest.run import write_plot
from backtest.score import PLACEBO_SEEDS, contributors, pack_window, placebo_stats, resolve_windows
from backtest.serialize import write_payload
from backtest.signals import investable_mask, month_end_dates, top_fraction_weights, trailing_return

MEMBERSHIP_URL = (
    "https://raw.githubusercontent.com/fja05680/sp500/master/"
    "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv"
)
PRICE_START = "2004-01-01"
MIN_OVERLAP_DAYS = 20
JUMP = 2.0
LOOKBACK = 252
SKIP = 21
TOP_FRAC = 0.20

# Same company, new ticker. Mergers are not here: the acquirer's history is not
# the target's history. Each alias is used only if its prices overlap the old
# ticker's membership.
RENAMES = {
    "FB": "META",
    "ANTM": "ELV",
    "WLTW": "WTW",
    "FBHS": "FBIN",
    "NLOK": "GEN",
    "VIAC": "PARA",
    "DISCA": "WBD",
}


def pit_cache_dir() -> Path:
    return EXPERIMENT_ROOT / "data" / "backtest-pit"


def membership_path() -> Path:
    return pit_cache_dir() / "membership.csv"


def normalize_symbol(symbol: str) -> str:
    return symbol.strip().upper().replace(".", "-")


def load_snapshots(path: Path | None = None) -> pd.Series:
    """Date -> tuple of Yahoo symbols. One row is the full index that day."""
    frame = pd.read_csv(path or membership_path(), parse_dates=["date"])
    frame = frame.dropna(subset=["date", "tickers"]).sort_values("date")
    frame = frame.drop_duplicates(subset=["date"], keep="last")
    sets = []
    for text in frame["tickers"]:
        names = []
        seen: set[str] = set()
        for raw in str(text).split(","):
            symbol = normalize_symbol(raw)
            if not symbol or symbol in seen:
                continue
            seen.add(symbol)
            names.append(symbol)
        sets.append(tuple(names))
    series = pd.Series(sets, index=pd.DatetimeIndex(frame["date"]), name="tickers")
    if series.index.has_duplicates or not series.index.is_monotonic_increasing:
        raise ValueError("membership dates must be unique and sorted")
    return series


def symbols_in_window(snapshots: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> list[str]:
    """Tickers whose membership interval touches ``start`` .. ``end``."""
    dates = list(snapshots.index)
    needed: set[str] = set()
    far = pd.Timestamp("2099-01-01")
    for index, date in enumerate(dates):
        until = dates[index + 1] if index + 1 < len(dates) else far
        if until <= start or date > end:
            continue
        needed.update(snapshots.iloc[index])
    return sorted(needed)


def membership_frame(snapshots: pd.Series, calendar: pd.DatetimeIndex, columns: list[str]) -> pd.DataFrame:
    """True when ``columns`` were index members, carrying the latest row forward."""
    column_index = {name: index for index, name in enumerate(columns)}
    matrix = np.zeros((len(snapshots), len(columns)), dtype=np.int8)
    for row, names in enumerate(snapshots.to_numpy()):
        keep = [column_index[name] for name in names if name in column_index]
        if keep:
            matrix[row, keep] = 1
    wide = pd.DataFrame(matrix, index=snapshots.index, columns=columns)
    aligned = wide.reindex(calendar, method="ffill")
    return aligned.fillna(0).astype(bool)


def overlap_days(prices: pd.Series, member: pd.Series) -> int:
    both = prices.notna() & member.reindex(prices.index).fillna(False)
    return int(both.sum())


def blank_jumps(prices: pd.DataFrame, max_jump: float = JUMP) -> tuple[pd.DataFrame, list[str]]:
    """Set a more-than-triple adjusted day to missing. Do not fill it back in."""
    jumped = prices.pct_change() > max_jump
    broken = [column for column in prices.columns if bool(jumped[column].fillna(False).any())]
    return prices.mask(jumped), broken


def segment_ids(prices: pd.DataFrame) -> pd.DataFrame:
    """A new id starts on each gap. A 12-month return may not cross one."""
    present = prices.notna()
    started = present & ~present.shift(1, fill_value=False)
    return started.cumsum().where(present)


def ensure_membership(refresh: bool = False) -> Path:
    path = membership_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not refresh:
        return path
    request = urllib.request.Request(MEMBERSHIP_URL, headers={"User-Agent": "ml-trading-backtest/0.1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        path.write_bytes(response.read())
    print(f"wrote membership file {path}")
    return path


def download_prices(refresh: bool = False) -> dict:
    folder = pit_cache_dir()
    folder.mkdir(parents=True, exist_ok=True)
    snapshots = load_snapshots()
    end = pd.Timestamp(fetch_end())
    symbols = symbols_in_window(snapshots, pd.Timestamp(PRICE_START), end)
    extra = sorted({target for source, target in RENAMES.items() if source in symbols and target not in symbols})
    queue = symbols + extra
    errors: dict[str, str] = {}

    def one(symbol: str) -> str:
        path = folder / f"{symbol}.csv"
        if path.exists() and not refresh:
            return "cached"
        for source_root in (cache_dir(), EXPERIMENT_ROOT / "data" / "backtest-holdout"):
            source = source_root / f"{symbol}.csv"
            if source.exists() and not refresh:
                shutil.copy(source, path)
                return "copied"
        frame = _fetch(symbol, PRICE_START, end.strftime("%Y-%m-%d"))
        frame.to_csv(path, index=False)
        return f"rows={len(frame)}"

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(one, symbol): symbol for symbol in queue}
        done = 0
        for future in as_completed(futures):
            symbol = futures[future]
            done += 1
            try:
                print(f"[{done}/{len(queue)}] {symbol}: {future.result()}")
            except Exception as exc:  # noqa: BLE001 - record and keep going
                errors[symbol] = str(exc)
                print(f"[{done}/{len(queue)}] {symbol}: ERROR {exc}")
    for symbol in (MARKET, CASH):
        try:
            one(symbol)
            print(f"{symbol}: ready")
        except Exception as exc:  # noqa: BLE001
            errors[symbol] = str(exc)
            print(f"{symbol}: ERROR {exc}")
    manifest = {"n_symbols": len(symbols), "n_alias_targets": len(extra), "errors": errors}
    (folder / "download-errors.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"downloaded {len(symbols)} membership symbols, {len(errors)} errors")
    return manifest


def _candidate_series(symbol: str, folder: Path) -> list[tuple[str, pd.Series]]:
    found = []
    own = folder / f"{symbol}.csv"
    if own.exists():
        found.append((symbol, _read_series(symbol, folder)))
    alias = RENAMES.get(symbol)
    if alias and (folder / f"{alias}.csv").exists():
        found.append((alias, _read_series(alias, folder)))
    return found


def load_pit() -> tuple[Market, dict]:
    folder = pit_cache_dir()
    snapshots = load_snapshots()
    spy = _read_series(MARKET, folder)
    cash = _read_series(CASH, folder)
    calendar = pd.DatetimeIndex(spy.dropna().index)
    start = pd.Timestamp(PRICE_START)
    symbols = symbols_in_window(snapshots, start, calendar.max())
    probe = membership_frame(snapshots, calendar, symbols)
    kept: list[pd.Series] = []
    rejected: list[dict[str, str | int]] = []
    aliased: list[dict[str, str | int]] = []
    for symbol in symbols:
        member = probe[symbol]
        chosen: tuple[str, pd.Series, int] | None = None
        best_overlap = 0
        for source, series in _candidate_series(symbol, folder):
            count = overlap_days(series, member)
            if count > best_overlap:
                best_overlap = count
                chosen = (source, series, count)
        if chosen is None or chosen[2] < MIN_OVERLAP_DAYS:
            rejected.append({"symbol": symbol, "overlap_days": best_overlap})
            continue
        source, series, count = chosen
        series = series.copy()
        series.name = symbol
        kept.append(series)
        if source != symbol:
            aliased.append({"symbol": symbol, "source": source, "overlap_days": count})
    if not kept:
        raise FileNotFoundError("point-in-time cache has no usable price files")
    prices = pd.concat(kept, axis=1).sort_index().reindex(calendar)
    prices = prices.ffill(limit=5)
    prices, broken = blank_jumps(prices)
    columns = list(prices.columns)
    members = membership_frame(snapshots, calendar, columns)
    cash = cash.reindex(calendar).ffill(limit=5)
    spy = spy.reindex(calendar)
    market = Market(
        prices=prices,
        spy=spy,
        cash=cash,
        sectors={column: "S&P 500" for column in columns},
        members=members,
    )
    coverage = _coverage(snapshots, prices, calendar)
    report = {
        "n_membership_symbols": len(symbols),
        "n_loaded": len(columns),
        "n_rejected": len(rejected),
        "rejected": rejected,
        "aliased": aliased,
        "broken_jump_symbols": broken,
        "coverage": coverage,
        "membership_first": snapshots.index.min().strftime("%Y-%m-%d"),
        "membership_last": snapshots.index.max().strftime("%Y-%m-%d"),
    }
    return market, report


def _coverage(snapshots: pd.Series, prices: pd.DataFrame, calendar: pd.DatetimeIndex) -> dict:
    rows = []
    snap_dates = snapshots.index
    for dt in month_end_dates(calendar):
        prior = snap_dates[snap_dates <= dt]
        if len(prior) == 0:
            continue
        listed = snapshots.loc[prior[-1]]
        have = 0
        for symbol in listed:
            if symbol in prices.columns and pd.notna(prices.at[dt, symbol]):
                have += 1
        rows.append((dt, len(listed), have))
    listed_count = pd.Series([row[1] for row in rows])
    have_count = pd.Series([row[2] for row in rows])
    fraction = have_count / listed_count
    by_year: dict[str, dict[str, float]] = {}
    grouped: dict[int, list[float]] = {}
    for dt, listed_n, have_n in rows:
        grouped.setdefault(int(dt.year), []).append(have_n / listed_n)
    for year, values in grouped.items():
        series = pd.Series(values)
        by_year[str(year)] = {
            "median_price_fraction": float(series.median()),
            "min_price_fraction": float(series.min()),
        }
    return {
        "n_month_ends": int(len(rows)),
        "median_members": float(listed_count.median()),
        "median_with_price": float(have_count.median()),
        "median_price_fraction": float(fraction.median()),
        "min_price_fraction": float(fraction.min()),
        "max_price_fraction": float(fraction.max()),
        "by_year": by_year,
    }


class PointInTimeMomentum:
    """12-1 top quintile, eligible only if the name was a member that month-end."""

    name = "xsmom-12-1-top20"
    family = "xsmom"

    def __init__(
        self,
        lookback: int = LOOKBACK,
        skip: int = SKIP,
        top_frac: float = TOP_FRAC,
        history: int | None = None,
        name: str | None = None,
    ) -> None:
        self.lookback = lookback
        self.skip = skip
        self.top_frac = top_frac
        # None keeps the original 12-1 behavior: the history screen matches the signal.
        # 6-1 uses a 252-session screen so the shorter signal does not relax who is allowed in.
        self.history = lookback if history is None else history
        self.name = name or "xsmom-12-1-top20"
        self.params = {
            "lookback": lookback,
            "skip": skip,
            "top_frac": top_frac,
            "history": self.history,
            "universe": "pit-sp500",
        }

    def target_weights(self, market: Market) -> pd.DataFrame:
        if market.members is None:
            raise ValueError("point-in-time momentum needs market.members")
        prices = market.prices
        signal = trailing_return(prices, self.lookback, self.skip)
        segments = segment_ids(prices)
        same = segments.notna() & segments.shift(self.lookback).notna() & segments.eq(segments.shift(self.lookback))
        history = investable_mask(prices, lookback=self.history)
        eligible = history & signal.notna() & same & market.members
        return top_fraction_weights(signal, self.top_frac, eligible)


class PointInTimeEnsemble:
    """Top quintile of the average 6-1, 9-1, and 12-1 rank, members only.

    Ranks are computed inside the eligible member set. A non-member does not
    move a member's percentile.
    """

    name = "xsmom-ensemble-6-9-12"
    family = "ensemble_horizon"

    def __init__(self) -> None:
        self.lookbacks = (126, 189, 252)
        self.skip = 21
        self.top_frac = TOP_FRAC
        self.history = 252
        self.params = {
            "lookbacks": "126,189,252",
            "skip": self.skip,
            "top_frac": self.top_frac,
            "history": self.history,
            "universe": "pit-sp500",
        }

    def target_weights(self, market: Market) -> pd.DataFrame:
        if market.members is None:
            raise ValueError("point-in-time ensemble needs market.members")
        prices = market.prices
        segments = segment_ids(prices)
        same = segments.notna() & segments.shift(252).notna() & segments.eq(segments.shift(252))
        history = investable_mask(prices, lookback=self.history) & market.members & same
        ranks = []
        for lookback in self.lookbacks:
            signal = trailing_return(prices, lookback, self.skip).where(history)
            ranks.append(signal.rank(axis=1, pct=True))
        averaged = (ranks[0] + ranks[1] + ranks[2]) / 3.0
        finite = pd.DataFrame(np.isfinite(averaged.to_numpy()), index=averaged.index, columns=averaged.columns)
        return top_fraction_weights(averaged, self.top_frac, history & finite)


class PointInTimeEqualWeight:
    """Equal weight of the members that pass the same 252-day history screen."""

    name = "ew-pit"
    family = "benchmark"

    def __init__(self) -> None:
        self.params = {"lookback": LOOKBACK, "universe": "pit-sp500"}

    def target_weights(self, market: Market) -> pd.DataFrame:
        if market.members is None:
            raise ValueError("point-in-time equal weight needs market.members")
        prices = market.prices
        eligible = investable_mask(prices, lookback=LOOKBACK) & market.members
        signal = eligible.astype(float).where(eligible)
        return top_fraction_weights(signal, top_frac=1.0, eligible=eligible)


class PointInTimeRandom:
    """Random quintile of the same member set the 12-1 book is allowed to rank."""

    family = "placebo"

    def __init__(self, seed: int) -> None:
        self.seed = int(seed)
        self.name = f"random-quintile-{seed}"
        self.params = {"seed": self.seed}

    def target_weights(self, market: Market) -> pd.DataFrame:
        if market.members is None:
            raise ValueError("point-in-time random book needs market.members")
        prices = market.prices
        signal = trailing_return(prices, LOOKBACK, SKIP)
        segments = segment_ids(prices)
        same = segments.notna() & segments.shift(LOOKBACK).notna() & segments.eq(segments.shift(LOOKBACK))
        eligible = investable_mask(prices, lookback=LOOKBACK) & signal.notna() & same & market.members
        weights = pd.DataFrame(float("nan"), index=prices.index, columns=prices.columns)
        for index, dt in enumerate(month_end_dates(prices.index)):
            rng = np.random.default_rng(self.seed * 1_000_003 + index)
            names = prices.columns[eligible.loc[dt].fillna(False).to_numpy()]
            alloc = pd.Series(0.0, index=prices.columns)
            if len(names) == 0:
                weights.loc[dt] = alloc
                continue
            n_pick = min(len(names), max(1, int(np.floor(len(names) * TOP_FRAC))))
            picks = rng.choice(names.to_numpy(), size=n_pick, replace=False)
            alloc[picks] = 1.0 / n_pick
            weights.loc[dt] = alloc
        return weights


def _window_excess(net: pd.Series, spy: pd.Series, start: pd.Timestamp, end: pd.Timestamp | None) -> dict:
    left = window_slice(net, start, end)
    right = window_slice(spy, start, end).reindex(left.index).fillna(0.0)
    gap = left - right
    return {
        "strategy_cagr": _cagr(left),
        "spy_cagr": _cagr(right),
        "spy_max_dd": _max_drawdown(right),
        "excess_mean_annual": float(gap.mean() * TRADING_DAYS) if len(gap) else float("nan"),
        "excess_t_monthly": _tstat(_monthly(gap)),
    }


def promising_patterns() -> list:
    """The two trials that beat 12-1 on the original validation Sharpe and active Sharpe.

    Chosen from that record before any point-in-time return was read. 6-1 was
    the closest miss. The 6/9/12 blend was the only other one above the champion
    on both of those validation numbers. Neither was accepted there.
    """
    return [
        PointInTimeMomentum(),
        PointInTimeMomentum(lookback=126, history=252, name="xsmom-6-1-top20"),
        PointInTimeEnsemble(),
    ]


def run_patterns() -> None:
    ensure_membership(refresh=False)
    download_prices(refresh=False)
    market, report = load_pit()
    windows = resolve_windows(market.prices.index)
    bench = run_backtest(market, PointInTimeEqualWeight())
    spy = series_return(market.spy)
    cash = series_return(market.cash)
    print(
        f"{'pattern':<24} {'window':<12} {'CAGR':>8} {'Sharpe':>8} {'maxDD':>8} "
        f"{'vsSPY':>8} {'tSPY':>7} {'tSel':>7}"
    )
    payload_patterns = {}
    plot_series = {}
    plot_start = windows["test"][0]
    for strategy in promising_patterns():
        result = run_backtest(market, strategy)
        scored = {
            name: summarize_window(result, bench, spy, cash, *bounds) for name, bounds in windows.items()
        }
        excess = {name: _window_excess(result.net, spy, *bounds) for name, bounds in windows.items()}
        for name, metrics in scored.items():
            print(
                f"{strategy.name:<24} {name:<12} {metrics.cagr:8.3f} {metrics.sharpe:8.3f} "
                f"{metrics.max_dd:8.3f} {excess[name]['excess_mean_annual']:8.3f} "
                f"{excess[name]['excess_t_monthly']:7.2f} {metrics.selection_t_monthly:7.2f}"
            )
        payload_patterns[strategy.name] = {
            "params": strategy.params,
            "metrics": {name: pack_window(metrics) for name, metrics in scored.items()},
            "versus_spy": excess,
        }
        plot_series[strategy.name] = result.net.loc[plot_start:]
    plot_series["SPY"] = spy.loc[plot_start:]
    write_plot(
        plot_series,
        results_dir() / "pit-patterns-test.png",
        "Point-in-time S&P 500, patterns that led on the original validation",
    )
    payload = {
        "universe": "S&P 500 membership on each date",
        "chosen_from": "original 59-name validation, before this point-in-time read",
        "used_to_change_us_champion": False,
        "confirmation_bar": "monthly t-stat of strategy minus SPY above 2",
        "last_session": market.prices.index.max().strftime("%Y-%m-%d"),
        "n_loaded": report["n_loaded"],
        "coverage_median_price_fraction": report["coverage"]["median_price_fraction"],
        "patterns": payload_patterns,
    }
    write_payload(results_dir() / "pit-patterns.json", payload)
    print(f"wrote {results_dir() / 'pit-patterns.json'}")


def main() -> None:
    ensure_membership(refresh=False)
    download_prices(refresh=False)
    market, report = load_pit()
    print(
        f"loaded {report['n_loaded']} of {report['n_membership_symbols']} symbols, "
        f"rejected {report['n_rejected']}, median price coverage {report['coverage']['median_price_fraction']:.3f}"
    )
    windows = resolve_windows(market.prices.index)
    for name, (start, end) in windows.items():
        stop = end.date() if end is not None else market.prices.index.max().date()
        print(f"  {name}: {start.date()} .. {stop}")
    strategy = PointInTimeMomentum()
    result = run_backtest(market, strategy)
    bench = run_backtest(market, PointInTimeEqualWeight())
    spy = series_return(market.spy)
    cash = series_return(market.cash)
    scored = {
        name: summarize_window(result, bench, spy, cash, *bounds) for name, bounds in windows.items()
    }
    ew = {name: summarize_window(bench, bench, spy, cash, *bounds) for name, bounds in windows.items()}
    excess = {name: _window_excess(result.net, spy, *bounds) for name, bounds in windows.items()}
    for name, metrics in scored.items():
        print(
            f"{name} CAGR {metrics.cagr:.3f} Sharpe {metrics.sharpe:.3f} "
            f"maxDD {metrics.max_dd:.3f} selection {metrics.selection_mean_annual:.3f} "
            f"t {metrics.selection_t_monthly:.2f} vs SPY t {excess[name]['excess_t_monthly']:.2f} "
            f"SPY CAGR {excess[name]['spy_cagr']:.3f} EW CAGR {ew[name].cagr:.3f}"
        )
    start, end = windows["test"]
    rows = contributors(result, market.prices, start, end)
    top = ", ".join(f"{row['symbol']} {row['pnl']:.3f}" for row in rows["top"][:5])
    print(f"test top pnl: {top} | top5 share {rows['top5_share_of_total_pnl']:.2f}")

    draws = []
    for seed in PLACEBO_SEEDS:
        placebo_result = run_backtest(market, PointInTimeRandom(seed))
        placebo_metrics = summarize_window(placebo_result, bench, spy, cash, *windows["test"])
        draws.append(placebo_metrics.selection_mean_annual)
        print(f"placebo {seed}: test selection {placebo_metrics.selection_mean_annual:.4f}")
    real = scored["test"].selection_mean_annual
    placebo = placebo_stats(real, draws)
    print(
        f"placebo median {placebo['placebo_median']:.4f} real {real:.4f} "
        f"fraction below {placebo['fraction_of_placebos_below_real']:.2f}"
    )

    plot_start = windows["test"][0]
    write_plot(
        {
            "12-1 point-in-time": result.net.loc[plot_start:],
            "equal weight of members": bench.net.loc[plot_start:],
            "SPY": spy.loc[plot_start:],
        },
        results_dir() / "pit-test.png",
        "Point-in-time S&P 500, frozen 12-1, locked test",
    )
    payload = {
        "rule": strategy.name,
        "universe": "S&P 500 membership on each date",
        "membership_file": "ai-experiments/data/backtest-pit/membership.csv",
        "used_to_change_us_champion": False,
        "last_session": market.prices.index.max().strftime("%Y-%m-%d"),
        "windows": {
            name: [start.strftime("%Y-%m-%d"), None if stop is None else stop.strftime("%Y-%m-%d")]
            for name, (start, stop) in windows.items()
        },
        "coverage": report["coverage"],
        "n_membership_symbols": report["n_membership_symbols"],
        "n_loaded": report["n_loaded"],
        "n_rejected": report["n_rejected"],
        "n_aliased": len(report["aliased"]),
        "aliased": report["aliased"],
        "broken_jump_symbols": report["broken_jump_symbols"],
        "membership_first": report["membership_first"],
        "membership_last": report["membership_last"],
        "rejected_symbols": [row["symbol"] for row in report["rejected"]],
        "metrics": {name: pack_window(metrics) for name, metrics in scored.items()},
        "equal_weight": {name: pack_window(metrics) for name, metrics in ew.items()},
        "versus_spy": excess,
        "test_contributors": rows,
        "placebo": placebo,
    }
    write_payload(results_dir() / "pit.json", payload)
    print(f"wrote {results_dir() / 'pit.json'}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "patterns":
        run_patterns()
    else:
        main()
