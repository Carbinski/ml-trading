import json

import pandas as pd

from src.backtest.serialize import write_payload
from src.backtest.tse import BENCHMARK_NAME, download_tse, drop_broken_series, parse_nikkei_html

HTML = """
<h2 id="Components">Components</h2>
<h3 id="Automotive">Automotive</h3>
<a href="https://www2.jpx.co.jp/tseHpFront/StockSearch.do?topSearchStr=7203">7203</a>
<a href="https://www2.jpx.co.jp/tseHpFront/StockSearch.do?topSearchStr=7203">7203</a>
<h3 id="Retail">Retail</h3>
<a href="https://www2.jpx.co.jp/tseHpFront/StockSearch.do?topSearchStr=9983">9983</a>
<a href="https://www2.jpx.co.jp/tseHpFront/StockSearch.do?topSearchStr=543A">543A</a>
<h2 id="Statistics">Statistics</h2>
<a href="https://www2.jpx.co.jp/tseHpFront/StockSearch.do?topSearchStr=9999">9999</a>
"""


def test_parser_reads_components_and_skips_the_statistics_section():
    block = ['<h3 id="S">S</h3><a href="?topSearchStr={:04d}">x</a>'.format(i) for i in range(200)]
    html = '<h2 id="Components"></h2>' + "".join(block) + '<h2 id="Statistics"></h2>'
    # The production parser rejects short tables. This fixture is long enough.
    rows = parse_nikkei_html(html)
    assert len(rows) == 200
    assert rows[0]["yahoo"] == "0000.T"
    assert rows[0]["sector"] == "S"


def test_parser_dedupes_and_stops_before_statistics():
    padded = HTML.replace(
        '<h2 id="Statistics">',
        "".join(f'<a href="?topSearchStr={8000 + i}">x</a>' for i in range(210)) + '<h2 id="Statistics">',
    )
    rows = parse_nikkei_html(padded)
    codes = [row["code"] for row in rows]
    assert codes[:3] == ["7203", "9983", "543A"]
    assert rows[2]["yahoo"] == "543A.T"
    assert "9999" not in codes
    assert codes.count("7203") == 1
    assert rows[0]["sector"] == "Automotive"
    assert rows[1]["sector"] == "Retail"


def test_a_one_day_triple_is_dropped_and_a_double_is_kept():
    index = pd.bdate_range("2012-01-01", periods=6)
    prices = pd.DataFrame(
        {
            "KEEP.T": [10.0, 11.0, 12.0, 24.0, 23.0, 22.0],
            "JUMP.T": [10.0, 10.0, 10.0, 40.0, 41.0, 39.0],
        },
        index=index,
    )
    kept, broken = drop_broken_series(prices, max_jump=2.0)
    assert broken == ["JUMP.T"]
    assert list(kept.columns) == ["KEEP.T"]


def test_a_stored_list_is_reused_without_fetching_wikipedia(monkeypatch, tmp_path):
    manifest = {
        "names": [{"code": "7203", "yahoo": "7203.T", "sector": "Automotive"}],
        "errors": {},
        "benchmark": "^N225",
        "cash": "zero yen return",
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "7203.T.csv").write_text("Date,Adj Close\n2020-01-02,1\n")
    (tmp_path / f"{BENCHMARK_NAME}.csv").write_text("Date,Adj Close\n2020-01-02,1\n")
    monkeypatch.setattr("src.backtest.tse.tse_cache_dir", lambda: tmp_path)

    def _refuse() -> str:
        raise AssertionError("Wikipedia was fetched for a stored list")

    monkeypatch.setattr("src.backtest.tse.fetch_nikkei_html", _refuse)
    loaded = download_tse()
    assert loaded["names"] == manifest["names"]


def test_result_json_uses_null_for_missing_numbers(tmp_path):
    dest = tmp_path / "out.json"
    write_payload(dest, {"sharpe": float("nan"), "name": "x"})
    assert '"sharpe": null' in dest.read_text()
