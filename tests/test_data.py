from datetime import date, timedelta

import pytest
from conftest import TODAY

from training import data
from training.errors import TrainingStopped


def days(count=120, rooms=30):
    return [{"date": (TODAY - timedelta(days=i)).isoformat(), "rooms_sold": rooms} for i in range(count, 0, -1)]


def check(rows, max_rooms=60):
    return data.check_occupancy(rows, TODAY, max_rooms)


def test_good_data_has_nothing_to_report():
    frame, report = check(days())
    assert (len(frame), report.problems, report.warnings) == (120, [], [])
    assert frame["ds"].is_monotonic_increasing


@pytest.mark.parametrize(
    ("value", "text"), [(-1, "below zero"), (61, "above MAX_ROOMS"), ("x", "not a number"), (float("inf"), "not a number")]
)
def test_impossible_values_are_serious(value, text):
    rows = days()
    rows[5]["rooms_sold"] = value
    assert any(text in p for p in check(rows)[1].problems)


def test_repeats():
    rows = days()
    assert "twice" in check(rows + [dict(rows[3])])[1].warnings[0]
    assert "two different numbers" in check(rows + [{**rows[3], "rooms_sold": 31}])[1].problems[0]


def test_future_is_serious_and_today_is_left_out():
    tomorrow = {"date": (TODAY + timedelta(days=1)).isoformat(), "rooms_sold": 3}
    assert "not happened" in check([*days(), tomorrow])[1].problems[0]
    frame, report = check([*days(), {"date": TODAY.isoformat(), "rooms_sold": 3}])
    assert (len(frame), report.problems) == (120, [])


def test_empty_number_is_unknown_not_zero():
    rows = days()
    rows[5]["rooms_sold"] = None
    frame, report = check(rows)
    assert len(frame) == 119 and frame["y"].min() == 30
    assert report.problems == [] and "1 days have no number" in report.warnings[0]


def test_missing_days_few_and_old_rows():
    assert "of 120 days" in check([r for i, r in enumerate(days()) if i != 9])[1].warnings[0]
    assert any("days have no number" in p for p in check([r for i, r in enumerate(days(300)) if i % 2 == 0])[1].problems)
    assert "At least" in check(days(50))[1].problems[0]
    assert "At least" in check([])[1].problems[0]
    assert "days ago" in check(days(300)[:-90])[1].problems[0]
    assert "days ago" in check(days(300)[:-20])[1].warnings[0]
    assert "zero rooms" in check(days(rooms=0))[1].problems[0]


def test_events_are_grouped_by_type_and_names_stay_out():
    row = {"date": "2026-12-29", "event_name": "Private name", "event_type": "Wedding ", "expected_impact": "High"}
    unclear = {"date": "2026-12-30", "event_name": "b", "event_type": None, "expected_impact": None}
    frame, warnings = data.check_events([row, {**row, "expected_impact": "low"}, unclear])
    assert frame["holiday"].tolist() == ["event_wedding", "event_other"]
    assert frame["lower_window"].tolist() == [-2, 0] and frame["upper_window"].tolist() == [2, 0]
    assert "Private" not in frame.to_csv() and len(warnings) == 1


def test_holiday_file_must_reach_far_enough():
    assert data.load_holidays(TODAY + timedelta(days=400))["ds"].max().year == 2030
    with pytest.raises(TrainingStopped, match="ends too early"):
        data.load_holidays(date(2031, 1, 1))
