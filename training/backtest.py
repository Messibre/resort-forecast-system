"""Honest tests: pretend to stand at a past day, forecast the next weeks, compare with what happened.

Every fold trains only on days before the fold. The same days are used for the model and for the simple methods.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from . import model as prophet_model
from .data import join_holidays
from .errors import TrainingStopped

FOLDS = 4
LONG_HISTORY_DAYS = 365
MIN_TRAIN_DAYS = 42
MIN_COVERAGE, MAX_COVERAGE = 0.60, 0.95
LAST_WEEK, LAST_YEAR = "Same weekday last week", "Same period last year"

# (history, holidays, yearly, days, max_rooms) -> frame with yhat, yhat_lower, yhat_upper
Forecaster = Callable[[pd.DataFrame, pd.DataFrame, bool, pd.Series, int | None], pd.DataFrame]


@dataclass(frozen=True)
class Fold:
    train: pd.DataFrame
    test: pd.DataFrame


def default_horizon(history: pd.DataFrame) -> int:
    span = (history["ds"].max() - history["ds"].min()).days + 1
    return 28 if span >= LONG_HISTORY_DAYS else 14


def make_folds(history: pd.DataFrame, horizon: int, count: int = FOLDS) -> list[Fold]:
    """Test windows sit next to each other at the end of the history. The oldest comes first."""
    last = history["ds"].max()
    folds = []
    for back in range(count, 0, -1):
        before = last - pd.Timedelta(days=horizon * back)
        until = before + pd.Timedelta(days=horizon)
        train = history[history["ds"] <= before]
        test = history[(history["ds"] > before) & (history["ds"] <= until)]
        if len(train) < MIN_TRAIN_DAYS or test.empty:
            raise TrainingStopped("There is not enough history to test the model. Nothing was published.")
        folds.append(Fold(train.reset_index(drop=True), test.reset_index(drop=True)))
    return folds


def last_week(train: pd.DataFrame, days: pd.Series) -> list[float | None]:
    """The newest known value for the same weekday."""
    by_weekday = train.groupby(train["ds"].dt.day_of_week)["y"].last()
    return [float(by_weekday[d.day_of_week]) if d.day_of_week in by_weekday.index else None for d in days]


def last_year(train: pd.DataFrame, days: pd.Series) -> list[float | None]:
    """The value 364 days before, so the weekday is the same. Uses the weeks next to it when that day is unknown."""
    known = dict(zip(train["ds"], train["y"], strict=True))
    out: list[float | None] = []
    for day in days:
        tries = (known.get(day - pd.Timedelta(days=n)) for n in (364, 371, 357))
        out.append(next((float(v) for v in tries if v is not None), None))
    return out


def scores(actual: np.ndarray, guess: np.ndarray) -> dict[str, float]:
    """MAE in rooms. WAPE is the total error divided by the total rooms (0.10 = 10%)."""
    error = np.abs(actual - guess)
    if actual.sum() <= 0:
        raise TrainingStopped("The test days have no rooms sold, so the error cannot be measured.")
    return {"mae": round(float(error.mean()), 3), "wape": round(float(error.sum() / actual.sum()), 4)}


def prophet_forecaster(
    history: pd.DataFrame, holidays: pd.DataFrame, yearly: bool, days: pd.Series, max_rooms: int | None
) -> pd.DataFrame:
    return prophet_model.forecast(prophet_model.train(history, holidays, yearly), days, max_rooms)


def run(
    history: pd.DataFrame,
    holidays: pd.DataFrame,
    events: pd.DataFrame,
    horizon: int,
    max_rooms: int | None = None,
    folds: int = FOLDS,
    forecaster: Forecaster = prophet_forecaster,
) -> dict[str, Any]:
    """Return the metrics saved with the model."""
    parts = make_folds(history, horizon, folds)
    shortest = parts[0].train["ds"]
    # One answer for all folds and the final model, so the test is about the model that is published.
    yearly = (shortest.max() - shortest.min()).days + 1 >= prophet_model.YEARLY_NEEDS_DAYS
    no_holidays, no_events = holidays.iloc[0:0], events.iloc[0:0]
    guesses: dict[str, list[pd.DataFrame]] = {"full": [], "holidays_only": [], "plain": []}
    simple: dict[str, list[float | None]] = {LAST_WEEK: [], LAST_YEAR: []}
    for fold in parts:
        days = fold.test["ds"]
        seen_events = events[events["ds"] <= days.max()]
        for key, used in (
            ("full", join_holidays(holidays, seen_events)),
            ("holidays_only", join_holidays(holidays, no_events)),
            ("plain", join_holidays(no_holidays, no_events)),
        ):
            guesses[key].append(forecaster(fold.train, used, yearly, days, max_rooms))
        simple[LAST_WEEK] += last_week(fold.train, days)
        simple[LAST_YEAR] += last_year(fold.train, days)

    actual = np.concatenate([fold.test["y"].to_numpy(dtype=float) for fold in parts])
    results = {k: pd.concat(v, ignore_index=True) for k, v in guesses.items()}
    model_scores = {k: scores(actual, v["yhat"].to_numpy()) for k, v in results.items()}
    # A simple method is only compared when it has an answer for every test day.
    baselines = {k: scores(actual, np.array(v, dtype=float)) for k, v in simple.items() if None not in v}
    if not baselines:
        raise TrainingStopped("No simple method could be calculated, so the model cannot be compared.")
    best = min(baselines, key=lambda name: baselines[name]["wape"])
    inside = (actual >= results["full"]["yhat_lower"].to_numpy()) & (actual <= results["full"]["yhat_upper"].to_numpy())
    test_days = pd.concat([fold.test["ds"] for fold in parts])
    return {
        **model_scores["full"],
        "coverage": round(float(inside.mean()), 4),
        "baseline_name": best,
        "baseline_mae": baselines[best]["mae"],
        "baseline_wape": baselines[best]["wape"],
        "folds": len(parts),
        "horizon_days": horizon,
        "test_days": len(actual),
        "test_from": test_days.min().date().isoformat(),
        "test_to": test_days.max().date().isoformat(),
        "yearly_pattern": yearly,
        "baselines": baselines,
        "without_events": model_scores["holidays_only"],
        "without_holidays_and_events": model_scores["plain"],
        "event_days_in_test": int(test_days.isin(events["ds"]).sum()),
        "holiday_days_in_test": int(test_days.isin(holidays["ds"]).sum()),
    }


def reasons_to_refuse(metrics: dict[str, Any]) -> list[str]:
    """An empty list means the model may be published."""
    reasons = []
    if not metrics["wape"] < metrics["baseline_wape"]:
        reasons.append(
            f"Its error ({metrics['wape']:.1%}) is not smaller than the simple method "
            f"'{metrics['baseline_name']}' ({metrics['baseline_wape']:.1%})."
        )
    if not MIN_COVERAGE <= metrics["coverage"] <= MAX_COVERAGE:
        reasons.append(
            f"Its 80% range held the real number on {metrics['coverage']:.0%} of the test days. "
            f"It must be from {MIN_COVERAGE:.0%} to {MAX_COVERAGE:.0%}."
        )
    return reasons
