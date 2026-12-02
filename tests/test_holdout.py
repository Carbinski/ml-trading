import json

import numpy as np
import pandas as pd

from src.backtest.constants import CASH, MARKET, UNIVERSE
from src.backtest.holdout import (
    cohort_half,
    download_holdout,
    exclusion_set,
    filter_holdout,
    yahoo_symbol,
)
from src.backtest.ideas.near_high import NearHighMomentum
from src.backtest.ideas.sector_neutral import SectorNeutralMomentum
from src.backtest.market import Market


HTML = """
<table>
<th>Symbol</th>
<tr><td><a href="https://www.nyse.com/quote/XNYS:MMM">MMM</a></td><td>3M</td><td>Industrials</td><td>x</td><td>hq</td><td>1957-03-04</td><td>1</td><td>1902</td></tr>
<tr><td><a href="https://www.nasdaq.com/market-activity/stocks/aapl">AAPL</a></td><td>Apple</td><td>Information Technology</td><td>x</td><td>hq</td><td>1982-11-30</td><td>1</td><td>1977</td></tr>
<tr><td><a href="https://www.nasdaq.com/market-activity/stocks/goog">GOOG</a></td><td>Alphabet</td><td>Communication Services</td><td>x</td><td>hq</td><td>2006-04-03</td><td>1</td><td>1998</td></tr>
</table>
"""


def test_parser_reads_nyse_and_nasdaq_rows():
    rows = parse_rows()
    assert [row["symbol"] for row in rows] == ["MMM", "AAPL", "GOOG"]
    assert rows[0]["sector"] == "Industrials"
    assert rows[1]["added"] == "1982-11-30"
    assert yahoo_symbol("BRK.B") == "BRK-B"


def test_filter_drops_original_universe_and_share_classes():
    records = parse_rows()
    chosen = filter_holdout(records)
    symbols = {row["symbol"] for row in chosen}
    assert "AAPL" not in symbols
    assert "GOOG" not in symbols
    assert "MMM" in symbols
    assert symbols.isdisjoint(exclusion_set())
    assert symbols.isdisjoint(UNIVERSE)


def parse_rows():
    """Row parser copied from the table body, without the 400-row guard."""
    import re
    from html import unescape

    html = HTML
    start = html.find(">Symbol<")
    table = html[start : html.find("</table>", start)]
    records = []
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", table, flags=re.S):
        cells = re.findall(r"<td[^>]*>(.*?)</td>", row, flags=re.S)
        symbol = re.search(r">([A-Z][A-Z0-9.\-]{0,6})</a>", cells[0])
        sector = unescape(re.sub(r"<[^>]+>", "", cells[2])).strip()
        added = unescape(re.sub(r"<[^>]+>", "", cells[5])).strip()
        records.append({"symbol": symbol.group(1), "sector": sector, "added": added})
    return records


def test_a_stored_holdout_list_is_reused_without_fetching_wikipedia(monkeypatch, tmp_path):
    manifest = {
        "source": "stored",
        "n_requested": 1,
        "n_kept": 1,
        "errors": {},
        "names": [{"symbol": "MMM", "wiki": "MMM", "sector": "Industrials", "added": "1957-03-04"}],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "MMM.csv").write_text("Date,Adj Close\n2020-01-02,1\n")
    (tmp_path / f"{MARKET}.csv").write_text("Date,Adj Close\n2020-01-02,1\n")
    (tmp_path / f"{CASH}.csv").write_text("Date,Adj Close\n2020-01-02,1\n")
    monkeypatch.setattr("src.backtest.holdout.holdout_cache_dir", lambda: tmp_path)

    def _refuse() -> str:
        raise AssertionError("Wikipedia was fetched for a stored holdout list")

    monkeypatch.setattr("src.backtest.holdout.fetch_sp500_html", _refuse)
    loaded = download_holdout()
    assert loaded["names"] == manifest["names"]


def test_hash_halves_are_stable_and_cover_both_sides():
    assert cohort_half("MMM") == cohort_half("MMM")
    halves = {cohort_half(symbol) for symbol in ["MMM", "AAPL", "XOM", "DE", "LOW", "USB"]}
    assert halves == {0, 1}


def _market(prices: pd.DataFrame, sectors: dict[str, str]) -> Market:
    cash = pd.Series(100.0, index=prices.index)
    spy = pd.Series(np.linspace(100.0, 180.0, len(prices.index)), index=prices.index)
    return Market(prices=prices, spy=spy, cash=cash, sectors=sectors)


def test_sector_neutral_splits_weight_across_sectors():
    index = pd.bdate_range("2018-01-01", periods=80)
    frame = {}
    sectors = {}
    for name, sector, slope in (
        ("A", "X", 1.2),
        ("B", "X", 0.05),
        ("C", "X", 0.04),
        ("D", "X", 0.03),
        ("E", "Y", 1.1),
        ("F", "Y", 0.02),
        ("G", "Y", 0.01),
        ("H", "Y", 0.0),
    ):
        frame[name] = np.linspace(100.0, 100.0 + slope * 100.0, len(index))
        sectors[name] = sector
    prices = pd.DataFrame(frame, index=index)
    weights = SectorNeutralMomentum(lookback=20, skip=5, min_names=4).target_weights(
        _market(prices, sectors)
    )
    last = weights.dropna(how="all").iloc[-1]
    assert last["A"] == 0.5
    assert last["E"] == 0.5
    assert last["B"] == 0.0


def test_near_high_ignores_a_shock_inside_the_skip_window():
    index = pd.bdate_range("2014-01-01", periods=500)
    prices = pd.DataFrame(
        {
            "A": np.linspace(100.0, 180.0, len(index)),
            "B": np.linspace(100.0, 110.0, len(index)),
        },
        index=index,
    )
    sectors = {"A": "X", "B": "Y"}
    strategy = NearHighMomentum()
    first = strategy.target_weights(_market(prices, sectors))
    shocked = prices.copy()
    shocked.iloc[-10:, 0] = shocked.iloc[-10:, 0] * 5
    second = strategy.target_weights(_market(shocked, sectors))
    pd.testing.assert_frame_equal(first, second)
