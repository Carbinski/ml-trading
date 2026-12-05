import pandas as pd

from backtest.market import Market
from backtest.pit import (
    MIN_OVERLAP_DAYS,
    PointInTimeMomentum,
    blank_jumps,
    load_pit,
    load_snapshots,
    membership_frame,
    normalize_symbol,
    overlap_days,
    segment_ids,
    symbols_in_window,
)
from backtest.signals import month_end_dates


def test_normalize_symbol_maps_share_class_dots():
    assert normalize_symbol(" brk.b ") == "BRK-B"
    assert normalize_symbol("AAPL") == "AAPL"


def test_membership_carries_the_latest_row_forward_and_stops_at_removal():
    snapshots = load_snapshots_from(
        [
            ("2020-01-02", "AAA,BBB"),
            ("2020-02-03", "BBB"),
        ]
    )
    calendar = pd.bdate_range("2020-01-01", "2020-02-10")
    members = membership_frame(snapshots, pd.DatetimeIndex(calendar), ["AAA", "BBB"])
    assert not bool(members.loc[pd.Timestamp("2020-01-01"), "AAA"])
    assert bool(members.loc[pd.Timestamp("2020-01-02"), "AAA"])
    assert bool(members.loc[pd.Timestamp("2020-01-31"), "AAA"])
    assert not bool(members.loc[pd.Timestamp("2020-02-03"), "AAA"])
    assert bool(members.loc[pd.Timestamp("2020-02-03"), "BBB"])
    needed = symbols_in_window(snapshots, pd.Timestamp("2020-02-01"), pd.Timestamp("2020-02-28"))
    assert needed == ["AAA", "BBB"]


def test_a_reused_ticker_with_no_overlap_is_rejected(monkeypatch, tmp_path):
    write_membership(
        tmp_path,
        [
            ("2010-01-04", "DEAD,LIVE"),
            ("2012-01-03", "LIVE"),
        ],
    )
    write_price(tmp_path, "DEAD", "2024-01-02", "2024-04-01")
    write_price(tmp_path, "LIVE", "2010-01-04", "2012-06-01")
    write_price(tmp_path, "SPY", "2010-01-04", "2012-06-01")
    write_price(tmp_path, "SHY", "2010-01-04", "2012-06-01")
    monkeypatch.setattr("backtest.pit.pit_cache_dir", lambda: tmp_path)
    monkeypatch.setattr("backtest.pit.RENAMES", {})
    market, report = load_pit()
    assert list(market.prices.columns) == ["LIVE"]
    assert report["n_rejected"] == 1
    assert report["rejected"][0]["symbol"] == "DEAD"
    assert report["rejected"][0]["overlap_days"] < MIN_OVERLAP_DAYS


def test_a_rename_alias_is_kept_when_it_covers_the_old_membership(monkeypatch, tmp_path):
    write_membership(tmp_path, [("2016-01-04", "OLD"), ("2018-01-02", "NEW")])
    write_price(tmp_path, "NEW", "2016-01-04", "2018-06-01")
    write_price(tmp_path, "SPY", "2016-01-04", "2018-06-01")
    write_price(tmp_path, "SHY", "2016-01-04", "2018-06-01")
    monkeypatch.setattr("backtest.pit.pit_cache_dir", lambda: tmp_path)
    monkeypatch.setattr("backtest.pit.RENAMES", {"OLD": "NEW"})
    market, report = load_pit()
    assert set(market.prices.columns) == {"OLD", "NEW"}
    assert report["aliased"][0]["symbol"] == "OLD"
    assert report["aliased"][0]["source"] == "NEW"


def test_a_triple_jump_breaks_the_series_and_non_members_get_no_weight():
    dates = pd.bdate_range("2020-01-01", periods=40)
    prices = pd.DataFrame({"AAA": 10.0, "BBB": 10.0}, index=dates)
    prices.iloc[20, 0] = 40.0
    blanked, broken = blank_jumps(prices)
    assert broken == ["AAA"]
    assert pd.isna(blanked.iloc[20, 0])
    segments = segment_ids(blanked)
    assert segments.iloc[21, 0] != segments.iloc[19, 0]

    members = pd.DataFrame(False, index=dates, columns=["AAA", "BBB"])
    ends = list(month_end_dates(dates))
    members.loc[ends[0], "BBB"] = True
    members.loc[ends[-1], "AAA"] = True
    market = Market(
        prices=prices,
        spy=pd.Series(100.0, index=dates),
        cash=pd.Series(100.0, index=dates),
        sectors={"AAA": "S&P 500", "BBB": "S&P 500"},
        members=members,
    )
    weights = PointInTimeMomentum(lookback=5, skip=1, top_frac=1.0).target_weights(market)
    assert weights.loc[ends[0], "BBB"] == 1.0
    assert weights.loc[ends[0], "AAA"] == 0.0
    assert weights.loc[ends[-1], "AAA"] == 1.0
    assert weights.loc[ends[-1], "BBB"] == 0.0


def test_a_shorter_signal_keeps_the_252_day_history_screen():
    dates = pd.bdate_range("2020-01-01", periods=40)
    prices = pd.DataFrame({"AAA": 10.0, "BBB": 12.0}, index=dates)
    members = pd.DataFrame({"AAA": True, "BBB": True}, index=dates)
    market = Market(
        prices=prices,
        spy=pd.Series(100.0, index=dates),
        cash=pd.Series(100.0, index=dates),
        sectors={"AAA": "S&P 500", "BBB": "S&P 500"},
        members=members,
    )
    weights = PointInTimeMomentum(lookback=5, skip=1, history=252, name="xsmom-6-1-top20").target_weights(market)
    ends = list(month_end_dates(dates))
    assert weights.loc[ends[-1]].fillna(0.0).sum() == 0.0


def test_overlap_days_counts_only_member_sessions_with_a_price():
    index = pd.bdate_range("2020-01-01", periods=10)
    prices = pd.Series(1.0, index=index)
    prices.iloc[:4] = pd.NA
    member = pd.Series(True, index=index)
    member.iloc[-3:] = False
    assert overlap_days(prices, member) == 3


def load_snapshots_from(rows: list[tuple[str, str]]) -> pd.Series:
    frame = pd.DataFrame(rows, columns=["date", "tickers"])
    path = None
    return _series_from_frame(frame)


def _series_from_frame(frame: pd.DataFrame) -> pd.Series:
    from pathlib import Path
    import tempfile

    handle = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
    Path(handle.name).write_text(frame.to_csv(index=False))
    return load_snapshots(Path(handle.name))


def write_membership(folder, rows: list[tuple[str, str]]) -> None:
    pd.DataFrame(rows, columns=["date", "tickers"]).to_csv(folder / "membership.csv", index=False)


def write_price(folder, symbol: str, start: str, end: str) -> None:
    index = pd.bdate_range(start, end)
    pd.DataFrame({"Date": index, "Adj Close": 100.0}).to_csv(folder / f"{symbol}.csv", index=False)
