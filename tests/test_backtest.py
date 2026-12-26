import numpy as np
import pandas as pd
import pytest
from conftest import TODAY

from training import backtest, data
from training.errors import TrainingStopped
from training.invented import InventedDatabase

NO_EVENTS = pd.DataFrame(columns=data.HOLIDAY_COLUMNS)


def history(days):
    return data.check_occupancy(InventedDatabase(TODAY, days).occupancy(), TODAY, 60)[0]


def frame_of(values, width=5):
    values = np.asarray(values, dtype=float)
    return pd.DataFrame({"yhat": values, "yhat_lower": values - width, "yhat_upper": values + width})


def test_no_fold_sees_its_own_future():
    rows = history(1200)
    events = pd.DataFrame(
        {
            "ds": [rows["ds"].max(), rows["ds"].max() + pd.Timedelta(days=9)],
            "holiday": "event_x",
            "lower_window": 0,
            "upper_window": 0,
        }
    )
    calls = []

    def spy(train, used, yearly, days, max_rooms):
        calls.append(days.min())
        assert train["ds"].max() < days.min()
        assert (days.max() - train["ds"].max()).days == 28
        used_events = used[used["holiday"].str.startswith("event_")]
        assert used_events.empty or used_events["ds"].max() <= days.max()
        assert yearly
        return frame_of([30] * len(days))

    metrics = backtest.run(rows, NO_EVENTS, events, 28, forecaster=spy)
    assert len(set(calls)) == metrics["folds"] == 4
    assert metrics["test_days"] == 4 * 28
    assert set(metrics["baselines"]) == {backtest.LAST_WEEK, backtest.LAST_YEAR}


def test_simple_methods_use_only_the_past_and_the_right_weekday():
    ds = pd.Series(pd.date_range("2024-01-01", periods=500))
    train = pd.DataFrame({"ds": ds, "y": np.arange(500.0)})
    days = pd.Series(pd.date_range(ds.max() + pd.Timedelta(days=1), periods=14))
    assert backtest.last_week(train, days) == [493.0 + i % 7 for i in range(14)]
    assert backtest.last_year(train, days) == [500.0 + i - 364 for i in range(14)]
    assert backtest.last_year(train.tail(100), days) == [None] * 14


def test_scores():
    assert backtest.scores(np.array([10.0, 30.0]), np.array([12.0, 26.0])) == {"mae": 3.0, "wape": 0.15}
    with pytest.raises(TrainingStopped):
        backtest.scores(np.array([0.0]), np.array([1.0]))


def test_yearly_pattern_and_last_year_need_enough_history():
    guess = lambda train, used, yearly, days, cap: frame_of([30] * len(days))  # noqa: E731
    metrics = backtest.run(history(200), NO_EVENTS, NO_EVENTS, 14, forecaster=guess)
    assert metrics["yearly_pattern"] is False
    assert set(metrics["baselines"]) == {backtest.LAST_WEEK}
    with pytest.raises(TrainingStopped, match="not enough history"):
        backtest.make_folds(history(90), 14)


GOOD = {"wape": 0.10, "baseline_wape": 0.12, "baseline_name": "x", "coverage": 0.8}


@pytest.mark.parametrize(
    ("change", "refused"),
    [
        ({}, 0),
        ({"wape": 0.12}, 1),  # equal is not better
        ({"wape": 0.2}, 1),
        ({"coverage": 0.3}, 1),
        ({"coverage": 1.0}, 1),
        ({"wape": float("nan")}, 1),
        ({"wape": 0.2, "coverage": float("nan")}, 2),
    ],
)
def test_gate(change, refused):
    assert len(backtest.reasons_to_refuse({**GOOD, **change})) == refused
