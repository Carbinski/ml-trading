"""Download adjusted closes from the Yahoo chart API and load a Market."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from backtest.constants import CASH, MARKET, UNIVERSE, cache_dir
from backtest.market import Market

USER_AGENT = "Mozilla/5.0 (compatible; ml-trading-backtest/0.1)"


def parse_chart_payload(payload: dict) -> pd.DataFrame:
    chart = payload.get("chart", {})
    result = chart.get("result") or [None]
    block = result[0]
    if not block or "timestamp" not in block:
        error = chart.get("error") or "empty chart result"
        raise ValueError(str(error))
    stamps = pd.to_datetime(block["timestamp"], unit="s", utc=True).tz_convert(
        "America/New_York"
    )
    dates = pd.Series(stamps).dt.normalize().dt.tz_localize(None)
    indicators = block.get("indicators", {})
    adj_block = (indicators.get("adjclose") or [{}])[0]
    adjusted = adj_block.get("adjclose")
    close = (indicators.get("quote") or [{}])[0].get("close")
    values = adjusted if adjusted is not None else close
    if values is None:
        raise ValueError("chart payload has no close")
    frame = pd.DataFrame({"Date": dates, "Adj Close": values})
    frame = frame.dropna(subset=["Adj Close"])
    frame = frame[frame["Adj Close"] > 0]
    frame = frame.drop_duplicates(subset=["Date"], keep="last")
    return frame.sort_values("Date").reset_index(drop=True)


def _fetch(symbol: str, start: str, end: str) -> pd.DataFrame:
    period1 = int(pd.Timestamp(start, tz="UTC").timestamp())
    period2 = int(pd.Timestamp(end, tz="UTC").timestamp())
    quoted = urllib.parse.quote(symbol)
    url = (
        "https://query1.finance.yahoo.com/v8/finance/chart/"
        f"{quoted}?period1={period1}&period2={period2}&interval=1d&events=div%7Csplits"
    )
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = json.loads(response.read().decode())
            return parse_chart_payload(payload)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise RuntimeError(f"{symbol}: {exc}") from exc
            last_error = exc
            time.sleep(1.5 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
            last_error = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"{symbol}: {last_error}")


def fetch_end() -> str:
    """Chart request end, a couple of days past today so the last session is included."""
    return (pd.Timestamp.utcnow().normalize() + pd.Timedelta(days=2)).strftime("%Y-%m-%d")


def download(start: str = "2004-01-01", end: str | None = None, refresh: bool = False) -> dict:
    if end is None:
        end = fetch_end()
    folder = cache_dir()
    folder.mkdir(parents=True, exist_ok=True)
    symbols = list(UNIVERSE) + [MARKET, CASH]
    errors: dict[str, str] = {}

    def one(symbol: str) -> str:
        path = folder / f"{symbol}.csv"
        if path.exists() and not refresh:
            return "cached"
        frame = _fetch(symbol, start, end)
        frame.to_csv(path, index=False)
        return f"rows={len(frame)}"

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(one, symbol): symbol for symbol in symbols}
        for future in as_completed(futures):
            symbol = futures[future]
            try:
                print(f"{symbol}: {future.result()}")
            except Exception as exc:  # noqa: BLE001 - record and continue
                errors[symbol] = str(exc)
                print(f"{symbol}: ERROR {exc}")

    manifest = {
        "start": start,
        "end": end,
        "symbols": symbols,
        "errors": errors,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if errors:
        print(f"failed: {sorted(errors)}")
    return manifest


def _read_series(symbol: str, folder: Path | None = None) -> pd.Series:
    path = (folder or cache_dir()) / f"{symbol}.csv"
    frame = pd.read_csv(path, parse_dates=["Date"])
    frame = frame.dropna(subset=["Adj Close"])
    frame = frame[frame["Adj Close"] > 0]
    frame = frame.sort_values("Date").drop_duplicates(subset=["Date"], keep="last")
    series = frame.set_index("Date")["Adj Close"].astype(float)
    series.name = symbol
    series.index = pd.DatetimeIndex(series.index).tz_localize(None)
    return series.sort_index()


def load_market() -> Market:
    folder = cache_dir()
    missing = [symbol for symbol in list(UNIVERSE) + [MARKET, CASH] if not (folder / f"{symbol}.csv").exists()]
    if missing:
        raise FileNotFoundError(f"missing cache files: {missing}. Run download first.")
    columns = []
    kept: dict[str, str] = {}
    for symbol, sector in UNIVERSE.items():
        series = _read_series(symbol)
        if series.empty:
            print(f"drop empty {symbol}")
            continue
        columns.append(series)
        kept[symbol] = sector
    prices = pd.concat(columns, axis=1).sort_index()
    prices = prices.ffill(limit=5)
    spy = _read_series(MARKET)
    cash = _read_series(CASH)
    calendar = spy.dropna().index
    prices = prices.reindex(calendar).ffill(limit=5)
    cash = cash.reindex(calendar).ffill(limit=5)
    spy = spy.reindex(calendar)
    prices.index = pd.DatetimeIndex(prices.index)
    return Market(prices=prices, spy=spy, cash=cash, sectors=kept)
