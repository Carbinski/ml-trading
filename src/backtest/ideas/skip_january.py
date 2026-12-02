"""12-1 momentum that is in cash across January.

December's month-end decision is the one the engine holds through January,
after the one-session lag. That decision is set to cash. Every other month
matches the champion.
"""

from __future__ import annotations

import pandas as pd

from src.backtest.ideas import register
from src.backtest.market import Market
from src.backtest.signals import month_end_dates
from src.backtest.strategies import CrossSectionalMomentum


@register
class SkipJanuary:
    """Champion 12-1 book, with the December month-end forced to cash."""

    name = "xsmom-skip-january"
    family = "skip_january"

    def __init__(self) -> None:
        self.inner = CrossSectionalMomentum()

    @property
    def params(self) -> dict[str, float | int | str]:
        return {"skip_month": 12, "lookback": 252, "skip": 21, "top_frac": 0.20}

    def target_weights(self, market: Market) -> pd.DataFrame:
        weights = self.inner.target_weights(market)
        for dt in month_end_dates(weights.index):
            if pd.Timestamp(dt).month == 12:
                weights.loc[dt] = 0.0
        return weights
