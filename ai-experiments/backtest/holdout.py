"""Disjoint S&P 500 names for a generalization check.

The list is the current Wikipedia constituent table minus the original
research universe. Membership does not depend on returns. Share classes of
names already in that universe are dropped too (GOOG alongside GOOGL).

Two ways of using the prices are fixed here, before any holdout result:

- history: keep the downloaded path, including the run-up before a name
  joined the index.
- post_addition: blank prices from before the Wikipedia "Date added" column.
  The book and the equal-weight benchmark can hold the name only after that
  date.

Companies that left the index or stopped trading are still absent.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from html import unescape
from pathlib import Path

import pandas as pd

from backtest.constants import CASH, EXPERIMENT_ROOT, MARKET, UNIVERSE, cache_dir
from backtest.data import USER_AGENT, _fetch, _read_series, fetch_end
from backtest.market import Market

WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
LONG_HISTORY_ON = pd.Timestamp("2005-01-01")
# Other share class of a name already used in the original universe.
SHARE_CLASS_PAIRS = {
    "GOOGL": "GOOG",
    "GOOG": "GOOGL",
    "BRK-B": "BRK-A",
    "BRK-A": "BRK-B",
    "BRK.B": "BRK-A",
    "FOXA": "FOX",
    "FOX": "FOXA",
    "NWSA": "NWS",
    "NWS": "NWSA",
    "UAA": "UA",
    "UA": "UAA",
}


def holdout_cache_dir() -> Path:
    return EXPERIMENT_ROOT / "data" / "backtest-holdout"


def cohort_half(symbol: str) -> int:
    """Stable 0/1 split from the ticker. Not from returns."""
    digest = hashlib.sha256(symbol.encode()).hexdigest()
    return int(digest[:8], 16) % 2


def parse_sp500_html(html: str) -> list[dict[str, str]]:
    start = html.find(">Symbol<")
    if start < 0:
        raise ValueError("S&P 500 table header not found")
    table = html[start : html.find("</table>", start)]
    records = []
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", table, flags=re.S):
        cells = re.findall(r"<td[^>]*>(.*?)</td>", row, flags=re.S)
        if len(cells) < 6:
            continue
        symbol = re.search(r">([A-Z][A-Z0-9.\-]{0,6})</a>", cells[0])
        if not symbol:
            continue
        sector = unescape(re.sub(r"<[^>]+>", "", cells[2])).strip()
        added = unescape(re.sub(r"<[^>]+>", "", cells[5])).strip()
        records.append({"symbol": symbol.group(1), "sector": sector, "added": added})
    if len(records) < 400:
        raise ValueError(f"parsed {len(records)} S&P rows, expected about 500")
    return records


def fetch_sp500_html() -> str:
    request = urllib.request.Request(WIKI_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8", errors="replace")


def exclusion_set() -> set[str]:
    blocked = set(UNIVERSE) | {MARKET, CASH}
    for symbol in list(blocked):
        pair = SHARE_CLASS_PAIRS.get(symbol)
        if pair:
            blocked.add(pair)
    return blocked


def yahoo_symbol(wiki_symbol: str) -> str:
    return wiki_symbol.replace(".", "-")


def filter_holdout(records: list[dict[str, str]]) -> list[dict[str, str]]:
    blocked = exclusion_set()
    chosen = []
    seen: set[str] = set()
    for record in records:
        yahoo = yahoo_symbol(record["symbol"])
        if yahoo in blocked or record["symbol"] in blocked or yahoo in seen:
            continue
        seen.add(yahoo)
        chosen.append(
            {
                "symbol": yahoo,
                "wiki": record["symbol"],
                "sector": record["sector"],
                "added": record["added"],
            }
        )
    return chosen


def _download_symbols(symbols: list[str], folder: Path, refresh: bool = False) -> dict[str, str]:
    folder.mkdir(parents=True, exist_ok=True)
    end = fetch_end()
    errors: dict[str, str] = {}

    def one(symbol: str) -> str:
        path = folder / f"{symbol}.csv"
        if path.exists() and not refresh:
            return "cached"
        frame = _fetch(symbol, "2004-01-01", end)
        frame.to_csv(path, index=False)
        return f"rows={len(frame)}"

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(one, symbol): symbol for symbol in symbols}
        done = 0
        for future in as_completed(futures):
            symbol = futures[future]
            done += 1
            try:
                print(f"[{done}/{len(symbols)}] {symbol}: {future.result()}")
            except Exception as exc:  # noqa: BLE001 - record and keep going
                errors[symbol] = str(exc)
                print(f"[{done}/{len(symbols)}] {symbol}: ERROR {exc}")
    return errors


def _ensure_benchmark(symbol: str, folder: Path, refresh: bool) -> None:
    dest = folder / f"{symbol}.csv"
    source = cache_dir() / f"{symbol}.csv"
    if dest.exists() and not refresh:
        return
    if source.exists() and not refresh:
        shutil.copy(source, dest)
        print(f"{symbol}: copied from the original cache")
        return
    frame = _fetch(symbol, "2004-01-01", fetch_end())
    frame.to_csv(dest, index=False)
    print(f"{symbol}: downloaded")


def download_holdout(refresh: bool = False) -> dict:
    """Download the holdout cache.

    A stored manifest is the membership list. A rerun does not fetch Wikipedia
    again unless ``refresh`` is true, so a constituent-page edit cannot change
    a finished study.
    """
    folder = holdout_cache_dir()
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / "manifest.json"
    if manifest_path.exists() and not refresh:
        manifest = json.loads(manifest_path.read_text())
        missing = [
            row["symbol"]
            for row in manifest["names"]
            if not (folder / f"{row['symbol']}.csv").exists()
        ]
        bench_missing = [symbol for symbol in (MARKET, CASH) if not (folder / f"{symbol}.csv").exists()]
        if not missing and not bench_missing:
            print(f"using stored holdout list, {manifest['n_kept']} names")
            return manifest
        if missing:
            errors = dict(manifest.get("errors", {}))
            errors.update(_download_symbols(missing, folder, refresh=False))
            manifest["errors"] = errors
            manifest_path.write_text(json.dumps(manifest, indent=2))
        for symbol in bench_missing:
            try:
                _ensure_benchmark(symbol, folder, refresh=False)
            except Exception as exc:  # noqa: BLE001
                print(f"{symbol}: ERROR {exc}")
        print(f"using stored holdout list, {manifest['n_kept']} names")
        return manifest
    records = filter_holdout(parse_sp500_html(fetch_sp500_html()))
    print(f"holdout names after dropping the original universe: {len(records)}")
    errors = _download_symbols([row["symbol"] for row in records], folder, refresh=refresh)
    for symbol in (MARKET, CASH):
        try:
            _ensure_benchmark(symbol, folder, refresh=refresh)
        except Exception as exc:  # noqa: BLE001
            errors[symbol] = str(exc)
            print(f"{symbol}: ERROR {exc}")
    kept = [row for row in records if (folder / f"{row['symbol']}.csv").exists() and row["symbol"] not in errors]
    manifest = {
        "source": WIKI_URL,
        "n_requested": len(records),
        "n_kept": len(kept),
        "errors": errors,
        "names": kept,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"kept {len(kept)} names, failed {len(errors)}")
    return manifest


def _series_frame(symbols: list[str], folder: Path) -> pd.DataFrame:
    columns = []
    for symbol in symbols:
        path = folder / f"{symbol}.csv"
        if not path.exists():
            continue
        series = _read_series(symbol, folder)
        if series.empty:
            continue
        columns.append(series)
    if not columns:
        raise FileNotFoundError("holdout cache has no price files")
    prices = pd.concat(columns, axis=1).sort_index()
    return prices


def load_holdout(cohort: str = "history") -> tuple[Market, list[dict[str, str]]]:
    if cohort not in {"history", "post_addition"}:
        raise ValueError("cohort must be history or post_addition")
    folder = holdout_cache_dir()
    manifest = json.loads((folder / "manifest.json").read_text())
    meta = [row for row in manifest["names"] if (folder / f"{row['symbol']}.csv").exists()]
    prices = _series_frame([row["symbol"] for row in meta], folder)
    if cohort == "post_addition":
        for row in meta:
            added = pd.Timestamp(row["added"])
            symbol = row["symbol"]
            if symbol not in prices.columns:
                continue
            prices.loc[prices.index < added, symbol] = pd.NA
    prices = prices.ffill(limit=5)
    spy = _read_series(MARKET, folder)
    cash = _read_series(CASH, folder)
    calendar = spy.dropna().index
    prices = prices.reindex(calendar).ffill(limit=5)
    nonempty = [column for column in prices.columns if prices[column].notna().any()]
    prices = prices[nonempty]
    sectors = {row["symbol"]: row["sector"] for row in meta if row["symbol"] in prices.columns}
    market = Market(
        prices=prices,
        spy=spy.reindex(calendar),
        cash=cash.reindex(calendar).ffill(limit=5),
        sectors=sectors,
    )
    return market, [row for row in meta if row["symbol"] in prices.columns]


def subset_market(market: Market, names: list[str]) -> Market:
    columns = [name for name in names if name in market.prices.columns and market.prices[name].notna().any()]
    if len(columns) < 8:
        raise ValueError(f"subset has only {len(columns)} names")
    return Market(
        prices=market.prices[columns].copy(),
        spy=market.spy,
        cash=market.cash,
        sectors={name: market.sectors[name] for name in columns},
    )


def long_history_names(market: Market) -> list[str]:
    names = []
    for column in market.prices.columns:
        first = market.prices[column].first_valid_index()
        if first is not None and first <= LONG_HISTORY_ON:
            names.append(column)
    return names


if __name__ == "__main__":
    download_holdout()
