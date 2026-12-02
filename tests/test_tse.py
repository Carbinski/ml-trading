from src.backtest.tse import parse_nikkei_html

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
    padded = HTML + "".join(
        f'<h3 id="X{i}">X</h3><a href="?topSearchStr={8000 + i}">x</a>' for i in range(210)
    )
    # Insert padding inside the components section, before Statistics.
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
