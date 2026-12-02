import json

import numpy as np
import pandas as pd

from src.backtest.accept import decide, plateau_ok
from src.backtest.constants import UNIVERSE
from src.backtest.data import parse_chart_payload
from src.backtest.engine import run_backtest
from src.backtest.market import Market
from src.backtest.metrics import WindowMetrics
from src.backtest.run import resolve_windows
from src.backtest.signals import month_end_dates, trailing_return
from src.backtest.strategies import CrossSectionalMomentum, EqualWeightMonthly


def _market_from_prices(prices: pd.DataFrame) -> Market:
    cash = pd.Series(100.0, index=prices.index, name="SHY")
    spy = prices.iloc[:, 0].copy()
    spy.name = "SPY"
    sectors = {column: "Test" for column in prices.columns}
    return Market(prices=prices, spy=spy, cash=cash, sectors=sectors)


def _metrics(**overrides) -> WindowMetrics:
    base = dict(
        n_days=252,
        cagr=0.10,
        vol=0.15,
        sharpe=0.80,
        max_dd=-0.20,
        turnover=1.00,
        active_sharpe=0.20,
        premium_mean_annual=0.08,
        selection_mean_annual=0.02,
        premium_t_monthly=1.0,
        selection_t_monthly=0.5,
        yearly={2015: 0.10, 2016: 0.08, 2017: 0.12, 2018: 0.02},
    )
    base.update(overrides)
    return WindowMetrics(**base)


def test_idea_modules_register():
    from src.backtest.ideas import REGISTRY, load_ideas

    load_ideas()
    assert {
        "xsmom-vol-target-15",
        "xsmom-ensemble-6-9-12",
        "residual-mom-12-1-top20",
        "reversal-1m-bottom20",
        "low-vol-63-bottom20",
        "xsmom-absolute-filter",
        "sector-neutral-12-1",
        "xsmom-spy-trend",
        "xsmom-inv-vol",
        "near-high-12-1-top20",
        "xsmom-dispersion-timing",
        "ltr-36-skip12-bottom20",
        "max-21-bottom20",
        "seasonal-month-12-24-36",
        "xsmom-6-1-top20",
        "xsmom-skip-january",
    } <= set(REGISTRY)


def test_sectors_cover_universe():
    assert len(UNIVERSE) >= 40
    assert len(set(UNIVERSE)) == len(UNIVERSE)


def test_resolve_windows_uses_preferred_dates_when_history_is_long():
    index = pd.bdate_range("2004-01-02", "2026-06-01")
    windows = resolve_windows(index)
    assert windows["train"] == (pd.Timestamp("2006-01-01"), pd.Timestamp("2015-01-01"))
    assert windows["validation"] == (pd.Timestamp("2015-01-01"), pd.Timestamp("2022-01-01"))
    assert windows["test"] == (pd.Timestamp("2022-01-01"), None)


def test_resolve_windows_short_sample_is_ordered_and_return_free():
    index = pd.bdate_range("2016-01-04", periods=252 * 8)
    windows = resolve_windows(index)
    assert windows["train"][1] == windows["validation"][0]
    assert windows["validation"][1] == windows["test"][0]
    assert windows["train"][0] < windows["validation"][0] < windows["test"][0]
    assert windows["test"][1] is None


def test_chart_parser_uses_adjusted_close_and_new_york_date():
    payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [1704205800, 1704292200],
                    "indicators": {
                        "quote": [{"close": [472.0, 468.0]}],
                        "adjclose": [{"adjclose": [457.0, 453.0]}],
                    },
                }
            ]
        }
    }
    frame = parse_chart_payload(payload)
    assert list(frame["Adj Close"]) == [457.0, 453.0]
    assert str(frame["Date"].iloc[0].date()) == "2024-01-02"


def test_momentum_formula_and_future_prices():
    index = pd.bdate_range("2014-01-01", periods=500)
    prices = pd.DataFrame(
        {
            "A": np.linspace(100.0, 110.0, len(index)),
            "B": np.linspace(100.0, 220.0, len(index)),
        },
        index=index,
    )
    manual = prices["B"].shift(21) / prices["B"].shift(252) - 1
    built = trailing_return(prices, 252, 21)["B"]
    pd.testing.assert_series_equal(built, manual, check_names=False)

    market = _market_from_prices(prices)
    strategy = CrossSectionalMomentum()
    first = strategy.target_weights(market)
    shocked = prices.copy()
    shocked.iloc[-10:, 0] = shocked.iloc[-10:, 0] * 5
    second = strategy.target_weights(_market_from_prices(shocked))
    pd.testing.assert_frame_equal(first, second)

    dates = month_end_dates(index)
    dt = dates[-1]
    assert first.loc[dt, "B"] == 1.0
    assert first.loc[dt, "A"] == 0.0


def test_execution_lag_does_not_earn_the_signal_day():
    index = pd.bdate_range("2020-01-01", periods=6)
    prices = pd.DataFrame({"A": [100.0, 110.0, 110.0, 121.0, 121.0, 121.0]}, index=index)

    class OneShot:
        name = "one-shot"
        family = "test"
        params = {}

        def target_weights(self, market):
            weights = pd.DataFrame(np.nan, index=market.prices.index, columns=["A"])
            weights.iloc[1, 0] = 1.0
            return weights

    result = run_backtest(
        _market_from_prices(prices),
        OneShot(),
        stock_cost_bps=0.0,
        cash_cost_bps=0.0,
    )
    # Signal on the +10% day. Next session is flat, so that 10% is not earned.
    assert result.weights.iloc[1, 0] == 0.0
    assert result.weights.iloc[2, 0] == 1.0
    assert result.net.iloc[1] == 0.0
    assert result.net.iloc[2] == 0.0
    assert abs(result.net.iloc[3] - 0.10) < 1e-12


def test_entry_cost_is_charged_once_on_the_holding_day():
    index = pd.bdate_range("2020-01-01", periods=5)
    prices = pd.DataFrame({"A": [100.0, 100.0, 110.0, 110.0, 110.0]}, index=index)

    class Enter:
        name = "enter"
        family = "test"
        params = {}

        def target_weights(self, market):
            weights = pd.DataFrame(np.nan, index=market.prices.index, columns=["A"])
            weights.iloc[1, 0] = 1.0
            return weights

    result = run_backtest(
        _market_from_prices(prices),
        Enter(),
        stock_cost_bps=10.0,
        cash_cost_bps=1.0,
    )
    # +10% move, stock notional 1.0 at 10 bps, leaving cash notional 1.0 at 1 bp.
    assert abs(result.net.iloc[2] - (0.10 - 0.001 - 0.0001)) < 1e-12
    assert result.net.iloc[0] == 0.0
    assert result.net.iloc[3] == 0.0


def test_equal_weight_matches_common_drift_after_entry():
    index = pd.bdate_range("2019-01-01", periods=80)
    drift = 100 * np.cumprod(np.repeat(1.001, len(index)))
    prices = pd.DataFrame({"A": drift, "B": drift}, index=index)
    market = _market_from_prices(prices)
    # Short lookback via the investable rule inside EqualWeightMonthly is 252,
    # so build a direct weight strategy that is 50/50 from the first month end.
    class Half:
        name = "half"
        family = "test"
        params = {}

        def target_weights(self, market):
            weights = pd.DataFrame(np.nan, index=market.prices.index, columns=market.prices.columns)
            weights.iloc[0, :] = 0.5
            return weights

    result = run_backtest(market, Half(), stock_cost_bps=0.0, cash_cost_bps=0.0)
    held = result.net.iloc[2:]
    assert np.allclose(held.to_numpy(), 0.001)


def test_acceptance_requires_lift_and_a_majority_of_years():
    champion_val = _metrics()
    champion_train = _metrics(sharpe=0.70, yearly={2006: 0.1})
    good_years = {2015: 0.12, 2016: 0.10, 2017: 0.14, 2018: 0.01}
    candidate_val = _metrics(sharpe=0.90, active_sharpe=0.30, yearly=good_years)
    candidate_train = _metrics(sharpe=0.66, yearly={2006: 0.1})
    accepted, reasons = decide(champion_val, champion_train, candidate_val, candidate_train)
    assert accepted, reasons

    tiny = _metrics(sharpe=0.83, active_sharpe=0.22, yearly=good_years)
    accepted, reasons = decide(champion_val, champion_train, tiny, candidate_train)
    assert not accepted
    assert any("no lift" in reason for reason in reasons)

    bad_years = {2015: 0.09, 2016: 0.07, 2017: 0.20, 2018: 0.01}
    unstable = _metrics(sharpe=0.95, active_sharpe=0.40, yearly=bad_years)
    accepted, reasons = decide(champion_val, champion_train, unstable, candidate_train)
    assert not accepted
    assert any("year-win" in reason for reason in reasons)


def test_plateau_rejects_an_isolated_spike():
    ok, _ = plateau_ok(0.10, [0.06, 0.07])
    assert ok
    ok, _ = plateau_ok(0.10, [0.01, 0.02])
    assert not ok
    ok, _ = plateau_ok(0.10, [0.08, -0.05])
    assert not ok


def test_parse_chart_error_message():
    try:
        parse_chart_payload({"chart": {"result": None, "error": {"description": "nope"}}})
    except ValueError as exc:
        assert "nope" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_equal_weight_class_is_fully_invested_on_a_long_sample():
    index = pd.bdate_range("2010-01-01", periods=400)
    rng = np.random.default_rng(0)
    prices = pd.DataFrame(
        {
            "A": 100 * np.cumprod(1 + rng.normal(0.0004, 0.01, len(index))),
            "B": 100 * np.cumprod(1 + rng.normal(0.0002, 0.01, len(index))),
            "C": 100 * np.cumprod(1 + rng.normal(0.0001, 0.01, len(index))),
        },
        index=index,
    )
    weights = EqualWeightMonthly().target_weights(_market_from_prices(prices))
    invested = weights.dropna(how="all")
    invested = invested[invested.sum(axis=1) > 0]
    assert len(invested) >= 3
    assert np.allclose(invested.sum(axis=1).to_numpy(), 1.0)


def test_chart_fixture_roundtrip_json():
    raw = json.dumps(
        {
            "chart": {
                "result": [
                    {
                        "timestamp": [1704205800],
                        "indicators": {"adjclose": [{"adjclose": [10.5]}]},
                    }
                ]
            }
        }
    )
    frame = parse_chart_payload(json.loads(raw))
    assert frame.loc[0, "Adj Close"] == 10.5
