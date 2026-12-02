import numpy as np
import pandas as pd

from src.backtest.ideas.dispersion_timing import DispersionTiming
from src.backtest.ideas.long_term_reversal import LongTermReversal
from src.backtest.ideas.lookback import MomentumLookback
from src.backtest.ideas.max_effect import MaxEffect
from src.backtest.ideas.seasonal import SeasonalMomentum
from src.backtest.ideas.skip_january import SkipJanuary
from src.backtest.signals import month_end_dates
from tests.test_backtest import _market_from_prices


def _panel(n_names: int, n_days: int, start: str = "2010-01-01") -> pd.DataFrame:
    index = pd.bdate_range(start, periods=n_days)
    columns = [chr(ord("A") + i) for i in range(n_names)]
    data = {column: np.linspace(100.0, 110.0 + i, n_days) for i, column in enumerate(columns)}
    return pd.DataFrame(data, index=index)


def _unchanged_month_ends(original: pd.DataFrame, extended: pd.DataFrame) -> None:
    """Month-ends that stay month-ends after days are appended. The boundary month moves."""
    extended_ends = set(month_end_dates(extended.index))
    common = [
        dt
        for dt in month_end_dates(original.index)
        if dt in extended_ends and dt < original.index[-1]
    ]
    assert common
    pd.testing.assert_frame_equal(original.loc[common], extended.loc[common])


def _append_shock(prices: pd.DataFrame) -> pd.DataFrame:
    extra_index = pd.bdate_range(prices.index[-1] + pd.Timedelta(days=1), periods=40)
    extra = pd.DataFrame(
        {column: float(prices[column].iloc[-1]) for column in prices.columns},
        index=extra_index,
    )
    extra.iloc[:, 0] = extra.iloc[:, 0] * 4
    return pd.concat([prices, extra])


def test_long_term_reversal_holds_the_worst_formation_and_ignores_the_skip_window():
    prices = _panel(6, 160)
    prices["A"] = np.linspace(200.0, 50.0, len(prices))
    strategy = LongTermReversal(lookback=40, skip=10)
    weights = strategy.target_weights(_market_from_prices(prices))
    last = month_end_dates(prices.index)[-1]
    assert weights.loc[last, "A"] == 1.0
    assert weights.drop(columns="A").loc[last].sum() == 0.0

    shocked = prices.copy()
    shocked.iloc[-8:, 0] = shocked.iloc[-8:, 0] * 5
    again = strategy.target_weights(_market_from_prices(shocked))
    pd.testing.assert_frame_equal(weights, again)


def test_max_effect_drops_the_spike_and_ignores_future_days():
    prices = _panel(6, 80)
    prices.iloc[-3, 0] = prices.iloc[-4, 0] * 2
    strategy = MaxEffect(window=5, investable_lookback=20)
    weights = strategy.target_weights(_market_from_prices(prices))
    last = month_end_dates(prices.index)[-1]
    assert weights.loc[last, "A"] == 0.0
    assert weights.loc[last].sum() == 1.0

    future = strategy.target_weights(_market_from_prices(_append_shock(prices)))
    _unchanged_month_ends(weights, future)


def test_dispersion_gate_is_cash_without_history_and_ignores_the_skip_window():
    prices = _panel(6, 400)
    strategy = DispersionTiming(history=4, min_history=3, min_names=4)
    weights = strategy.target_weights(_market_from_prices(prices))
    dates = list(month_end_dates(prices.index))
    assert weights.loc[dates[2]].sum() == 0.0
    shocked = prices.copy()
    shocked.iloc[-10:, 0] = shocked.iloc[-10:, 0] * 5
    again = strategy.target_weights(_market_from_prices(shocked))
    pd.testing.assert_frame_equal(weights, again)


def test_dispersion_is_cash_when_every_signal_matches():
    index = pd.bdate_range("2010-01-01", periods=400)
    prices = pd.DataFrame({column: np.linspace(100.0, 180.0, len(index)) for column in "ABCDEF"}, index=index)
    weights = DispersionTiming(history=6, min_history=3, min_names=4).target_weights(
        _market_from_prices(prices)
    )
    decided = weights.dropna(how="all")
    assert len(decided) > 3
    assert decided.sum(axis=1).max() == 0.0


def test_skip_january_zeros_december_only():
    prices = _panel(4, 500)
    weights = SkipJanuary().target_weights(_market_from_prices(prices))
    dates = [dt for dt in month_end_dates(prices.index) if weights.loc[dt].notna().any()]
    december = [dt for dt in dates if dt.month == 12]
    other = [dt for dt in dates if dt.month != 12 and weights.loc[dt].sum() > 0]
    assert december
    assert other
    assert all(weights.loc[dt].sum() == 0.0 for dt in december)


def test_lookback_6_1_prefers_the_steeper_name_and_ignores_a_recent_shock():
    prices = _panel(4, 400)
    prices["B"] = np.linspace(100.0, 400.0, len(prices))
    weights = MomentumLookback(126, "xsmom-6-1-top20").target_weights(_market_from_prices(prices))
    last = month_end_dates(prices.index)[-1]
    assert weights.loc[last, "B"] == 1.0
    shocked = prices.copy()
    shocked.iloc[-10:, 0] = shocked.iloc[-10:, 0] * 5
    again = MomentumLookback(126, "xsmom-6-1-top20").target_weights(_market_from_prices(shocked))
    pd.testing.assert_frame_equal(weights, again)


def test_seasonal_uses_the_same_calendar_month_and_ignores_future_days():
    index = pd.bdate_range("2008-01-01", periods=1200)
    prices = pd.DataFrame(100.0, index=index, columns=list("ABCDEF"))
    dates = list(month_end_dates(index))
    level = {column: 100.0 for column in prices.columns}
    for previous, current in zip(dates, dates[1:]):
        for column in prices.columns:
            level[column] *= 1.01
        if current.month == 1:
            level["A"] *= 1.40
        for column in prices.columns:
            prices.loc[previous:current, column] = np.linspace(
                prices.loc[previous, column],
                level[column],
                prices.loc[previous:current].shape[0],
            )
    strategy = SeasonalMomentum()
    weights = strategy.target_weights(_market_from_prices(prices))
    january = [dt for dt in dates if dt.month == 1 and dt.year >= 2012]
    assert january
    assert weights.loc[january[-1], "A"] == 1.0
    future = strategy.target_weights(_market_from_prices(_append_shock(prices)))
    _unchanged_month_ends(weights, future)
