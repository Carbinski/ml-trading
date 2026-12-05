"""One improvement per module.

A trial adds a single file here. The class sets `name` and `family`,
implements `target_weights(market) -> DataFrame`, and is decorated with
`register`. Decision-day weights only. NaN on other days. Long-only.
Gross exposure at most 1. Do not shift for execution lag.

Do not edit acceptance thresholds, window dates, or the engine lag.
"""

from __future__ import annotations

import importlib
import pkgutil

REGISTRY: dict[str, type] = {}


def register(cls):
    name = getattr(cls, "name", None)
    if not name:
        raise ValueError(f"{cls} is missing name")
    if name in REGISTRY and REGISTRY[name] is not cls:
        raise ValueError(f"duplicate strategy name {name}")
    REGISTRY[name] = cls
    return cls


def load_ideas() -> None:
    for module in pkgutil.iter_modules(__path__):
        if module.name.startswith("_"):
            continue
        importlib.import_module(f"{__name__}.{module.name}")
