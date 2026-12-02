"""Frozen 12-1 rule on the Tokyo Stock Exchange.

The US champion is not changed here. Membership is the current Nikkei 225
list from the English Wikipedia components section. Yahoo symbols are the
JPX code plus ``.T``. Names that fail to download are counted and dropped.
They are not dropped because of their returns. A series whose adjusted close
more than triples in one session is dropped: that print is a broken corporate
action join, not a tradable return.

The calendar is the Nikkei 225 price index, which does not include dividends.
Equal weight of the same names is the selection benchmark. Cash is a constant
price, so the premium is versus a zero yen return, not versus a T-bill fund.

Windows come from the Nikkei calendar through ``resolve_windows``. When the
history covers the preferred dates, those dates match the US study.
"""

from __future__ import annotations

import json
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from html import unescape
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.backtest.constants import REPO_ROOT
from src.backtest.data import USER_AGENT, _fetch, _read_series, fetch_end
from src.backtest.engine import run_backtest
from src.backtest.holdout import long_history_names, subset_market
from src.backtest.market import Market
from src.backtest.run import resolve_windows, write_plot
from src.backtest.score import PLACEBO_SEEDS, RandomQuintile, evaluate_book, pack_window, score_windows
from src.backtest.serialize import write_payload
from src.backtest.strategies import CrossSectionalMomentum, EqualWeightMonthly

WIKI_URL = "https://en.wikipedia.org/wiki/Nikkei_225"
BENCHMARK_YAHOO = "^N225"
BENCHMARK_NAME = "N225"
MIN_NAMES = 150


def tse_cache_dir() -> Path:
    return REPO_ROOT / "data" / "backtest-tse"


def parse_nikkei_html(html: str) -> list[dict[str, str]]:
    start = html.find('id="Components"')
    end = html.find('id="Statistics"')
    if start < 0 or end < start:
        raise ValueError("Nikkei components section not found")
    block = html[start:end]
    sector = "Unclassified"
    records: list[dict[str, str]] = []
    seen: set[str] = set()
    for match in re.finditer(r'<h3[^>]*id="([^"]+)"|topSearchStr=(\d{3,4}[A-Z]?)', block):
        heading = match.group(1)
        if heading:
            sector = unescape(heading).replace("_", " ")
            continue
        code = match.group(2)
        if code in seen:
            continue
        seen.add(code)
        records.append({"code": code, "yahoo": f"{code}.T", "sector": sector})
    if len(records) < 200:
        raise ValueError(f"parsed {len(records)} Nikkei rows, expected about 225")
    return records


def fetch_nikkei_html() -> str:
    request = urllib.request.Request(WIKI_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8", "replace")


def _download_one(file_stem: str, yahoo: str, folder: Path, refresh: bool) -> str:
    path = folder / f"{file_stem}.csv"
    if path.exists() and not refresh:
        return "cached"
    frame = _fetch(yahoo, "2004-01-01", fetch_end())
    frame.to_csv(path, index=False)
    return f"rows={len(frame)}"


def download_tse(refresh: bool = False) -> dict:
    """Download the Nikkei cache.

    A stored manifest is the membership list. A rerun does not fetch Wikipedia
    again unless ``refresh`` is true.
    """
    folder = tse_cache_dir()
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / "manifest.json"
    if manifest_path.exists() and not refresh:
        stored = json.loads(manifest_path.read_text())
        records = stored["names"]
        errors = dict(stored.get("errors", {}))
        print(f"using stored Nikkei list, {len(records)} names")
        pending = [
            record
            for record in records
            if record["yahoo"] not in errors and not (folder / f"{record['yahoo']}.csv").exists()
        ]
        if not pending and (folder / f"{BENCHMARK_NAME}.csv").exists():
            print(f"kept {len(records) - len(errors)} names, failed {len(errors)}")
            return stored
    else:
        records = parse_nikkei_html(fetch_nikkei_html())
        errors = {}
        pending = records

    def one(record: dict[str, str]) -> tuple[str, str]:
        try:
            status = _download_one(record["yahoo"], record["yahoo"], folder, refresh)
            return record["yahoo"], status
        except Exception as exc:  # noqa: BLE001 - record and continue
            return record["yahoo"], f"ERROR {exc}"

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(one, record) for record in pending]
        for index, future in enumerate(as_completed(futures), start=1):
            symbol, status = future.result()
            print(f"[{index}/{len(pending)}] {symbol}: {status}", flush=True)
            if status.startswith("ERROR"):
                errors[symbol] = status
            else:
                errors.pop(symbol, None)

    bench = _download_one(BENCHMARK_NAME, BENCHMARK_YAHOO, folder, refresh)
    print(f"{BENCHMARK_NAME}: {bench}", flush=True)
    manifest = {
        "benchmark": BENCHMARK_YAHOO,
        "cash": "zero yen return",
        "names": records,
        "errors": errors,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"kept {len(records) - len(errors)} names, failed {len(errors)}")
    return manifest


def drop_broken_series(prices: pd.DataFrame, max_jump: float = 2.0) -> tuple[pd.DataFrame, list[str]]:
    """Drop a series whose adjusted close more than triples in one session.

    A Nikkei name cannot print that move inside the daily price limit. The
    cases in this cache are a relisting stitched onto a wiped-out quote and
    missed split adjustments. The jump is not a return the book could have
    earned.
    """
    lagged = prices.shift(1)
    returns = prices / lagged - 1.0
    broken = [column for column in prices.columns if bool((returns[column] > max_jump).fillna(False).any())]
    return prices.drop(columns=broken), broken


def load_tse() -> tuple[Market, list[str]]:
    folder = tse_cache_dir()
    manifest = json.loads((folder / "manifest.json").read_text())
    errors = set(manifest.get("errors", {}))
    columns = []
    sectors: dict[str, str] = {}
    for record in manifest["names"]:
        symbol = record["yahoo"]
        if symbol in errors or not (folder / f"{symbol}.csv").exists():
            continue
        series = _read_series(symbol, folder)
        if series.empty:
            continue
        columns.append(series)
        sectors[symbol] = record["sector"]
    if len(columns) < MIN_NAMES:
        raise RuntimeError(f"only {len(columns)} Tokyo names loaded, need {MIN_NAMES}")
    prices = pd.concat(columns, axis=1).sort_index()
    prices, broken = drop_broken_series(prices)
    prices = prices.ffill(limit=5)
    benchmark = _read_series(BENCHMARK_NAME, folder)
    calendar = benchmark.dropna().index
    prices = prices.reindex(calendar).ffill(limit=5)
    prices = prices.dropna(axis=1, how="all")
    sectors = {name: sectors[name] for name in prices.columns}
    cash = pd.Series(100.0, index=calendar, name="ZERO")
    benchmark = benchmark.reindex(calendar)
    market = Market(prices=prices, spy=benchmark, cash=cash, sectors=sectors)
    return market, broken


def _equal_weight(market: Market) -> dict:
    _, scored = score_windows(market, EqualWeightMonthly(), include_test=True)
    return {name: pack_window(metrics) for name, metrics in scored.items()}


def _plot(market: Market, result, filename: str) -> None:
    bench = run_backtest(market, EqualWeightMonthly())
    start, end = resolve_windows(market.prices.index)["test"]
    series = {
        "12-1": result.net.loc[start:],
        "equal weight": bench.net.loc[start:],
        "Nikkei 225 price index": market.spy.pct_change().loc[start:].fillna(0.0),
    }
    if end is not None:
        series = {name: values.loc[:end] for name, values in series.items()}
    write_plot(
        series,
        REPO_ROOT / "results" / "backtest" / filename,
        "Nikkei names listed by 2005, frozen 12-1, yen returns",
        ylabel="Growth of 1 yen",
    )


def main() -> None:
    manifest = download_tse()
    market, broken = load_tse()
    print("dropped broken adjusted series:", ", ".join(broken) if broken else "none")
    windows = resolve_windows(market.prices.index)
    print("windows")
    for name, (start, end) in windows.items():
        print(f"  {name}: {start.date()} .. {end.date() if end is not None else market.prices.index.max().date()}")
    full = evaluate_book(market, "Tokyo current members", CrossSectionalMomentum())
    long_names = long_history_names(market)
    print(f"long history through 2005: {len(long_names)}")
    long_market = subset_market(market, long_names)
    long_eval = evaluate_book(long_market, "Tokyo listed by 2005", CrossSectionalMomentum())
    _plot(long_market, long_eval["result"], "tse-long-history.png")

    real = long_eval["metrics"]["test"]["selection_mean_annual"]
    placebo_selection = []
    for seed in PLACEBO_SEEDS:
        _, scored = score_windows(long_market, RandomQuintile(seed), include_test=True)
        placebo_selection.append(scored["test"].selection_mean_annual)
        print(f"placebo {seed}: test selection {scored['test'].selection_mean_annual:.4f}")
    below = sum(value < real for value in placebo_selection)
    placebo = {
        "seeds": len(PLACEBO_SEEDS),
        "real_test_selection_mean_annual": real,
        "placebo_median": float(np.median(placebo_selection)),
        "placebo_mean": float(np.mean(placebo_selection)),
        "fraction_of_placebos_below_real": below / len(placebo_selection),
        "placebo_min": float(np.min(placebo_selection)),
        "placebo_max": float(np.max(placebo_selection)),
    }
    print(
        f"placebo median {placebo['placebo_median']:.4f}, real {real:.4f}, "
        f"fraction below {placebo['fraction_of_placebos_below_real']:.2f}"
    )

    def public(blob: dict) -> dict:
        return {key: value for key, value in blob.items() if key != "result"}

    payload = {
        "market": "Tokyo Stock Exchange, current Nikkei 225",
        "currency": "JPY",
        "benchmark": "Nikkei 225 price index, dividends excluded",
        "cash": "constant price, zero yen return",
        "rule": "xsmom-12-1-top20",
        "used_to_change_us_champion": False,
        "n_wiki": len(manifest["names"]),
        "n_failed": len(manifest.get("errors", {})),
        "n_loaded": int(market.prices.shape[1]),
        "dropped_broken_series": broken,
        "last_session": market.prices.index.max().strftime("%Y-%m-%d"),
        "windows": {
            name: [start.strftime("%Y-%m-%d"), None if end is None else end.strftime("%Y-%m-%d")]
            for name, (start, end) in windows.items()
        },
        "full": public(full),
        "long_history": public(long_eval),
        "equal_weight": {
            "full": _equal_weight(market),
            "long_history": _equal_weight(long_market),
        },
        "placebo": placebo,
    }
    dest = REPO_ROOT / "results" / "backtest" / "tse.json"
    write_payload(dest, payload)
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
