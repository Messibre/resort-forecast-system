"""Checks the data before training. Serious problems stop the job. Small ones go in the report."""

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import pandas as pd

from .errors import TrainingStopped
from .ethiopian_calendar import CSV_PATH

MIN_KNOWN_DAYS = 112
MAX_MISSING_SHARE = 0.2
OLD_DATA_DAYS, TOO_OLD_DATA_DAYS = 7, 60
MIN_FUTURE_HOLIDAY_DAYS = 400
WINDOW_BY_IMPACT = {"low": 0, "medium": 1, "high": 2}
HOLIDAY_COLUMNS = ["ds", "holiday", "lower_window", "upper_window"]


@dataclass
class DataReport:
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _days_text(days: Iterable[date]) -> str:
    ordered = sorted(set(days))
    more = f" and {len(ordered) - 5} more" if len(ordered) > 5 else ""
    return ", ".join(d.isoformat() for d in ordered[:5]) + more


def _to_date(value: Any) -> date | None:
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        return None


def check_occupancy(rows: list[dict[str, Any]], today: date, max_rooms: int | None) -> tuple[pd.DataFrame, DataReport]:
    """Return clean rows (ds, y) and a report. The frame can only be used when the report has no problems."""
    report = DataReport()
    known: dict[date, float] = {}
    bad: dict[str, list[date]] = {k: [] for k in ("clash", "repeat", "future", "negative", "number", "high", "empty")}
    unreadable = 0
    for row in rows:
        day = _to_date(row["date"])
        if day is None:
            unreadable += 1
            continue
        if day == today:
            continue  # the day is not finished
        if row["rooms_sold"] is None:
            bad["empty"].append(day)
            continue
        try:
            rooms = float(row["rooms_sold"])
        except (TypeError, ValueError):
            rooms = math.nan
        if day > today:
            bad["future"].append(day)
        elif not math.isfinite(rooms):
            bad["number"].append(day)
        elif rooms < 0:
            bad["negative"].append(day)
        elif max_rooms is not None and rooms > max_rooms:
            bad["high"].append(day)
        elif day in known:
            bad["repeat" if known[day] == rooms else "clash"].append(day)
        else:
            known[day] = rooms

    if unreadable:
        report.problems.append(f"{unreadable} rows have a date that cannot be read.")
    for key, text in (
        ("future", "Rooms are entered for days that have not happened"),
        ("negative", "Rooms are below zero"),
        ("number", "Rooms are not a number"),
        ("high", f"Rooms are above MAX_ROOMS ({max_rooms})"),
        ("clash", "The same day has two different numbers"),
    ):
        if bad[key]:
            report.problems.append(f"{text}: {_days_text(bad[key])}.")
    if bad["repeat"]:
        report.warnings.append(f"The same day is there twice with the same number: {_days_text(bad['repeat'])}.")
    if bad["empty"]:
        report.warnings.append(
            f"{len(set(bad['empty']))} days have no number and were left out: {_days_text(bad['empty'])}."
        )

    if len(known) < MIN_KNOWN_DAYS:
        report.problems.append(f"There are {len(known)} usable days. At least {MIN_KNOWN_DAYS} are needed.")
    if known:
        first, last = min(known), max(known)
        span = (last - first).days + 1
        gaps = [first + timedelta(days=i) for i in range(span) if first + timedelta(days=i) not in known]
        if gaps:
            text = f"{len(gaps)} of {span} days have no number: {_days_text(gaps)}."
            (report.problems if len(gaps) > MAX_MISSING_SHARE * span else report.warnings).append(text)
        age = (today - last).days
        if age > OLD_DATA_DAYS:
            text = f"The newest day is {last.isoformat()}, {age} days ago."
            (report.problems if age > TOO_OLD_DATA_DAYS else report.warnings).append(text)
        if not any(known.values()):
            report.problems.append("Every day has zero rooms.")
    days = sorted(known)
    frame = pd.DataFrame({"ds": pd.to_datetime(days), "y": [known[d] for d in days]})
    return frame, report


def event_slug(event_type: object) -> str:
    """Group by type, not by name: a model can only learn from things that happen again. Names also stay private."""
    text = re.sub(r"[^a-z0-9]+", "_", str(event_type or "").lower()).strip("_") or "other"
    return "event_" + text.replace("_delim_", "_")  # "_delim_" has a special meaning in Prophet


def check_events(rows: list[dict[str, Any]]) -> tuple[pd.DataFrame, list[str]]:
    """Turn events into Prophet holidays. A bigger expected impact also covers the days before and after."""
    warnings: list[str] = []
    widest: dict[tuple[date, str], int] = {}
    unreadable = unknown_impact = 0
    for row in rows:
        day = _to_date(row["date"])
        if day is None:
            unreadable += 1
            continue
        impact = str(row["expected_impact"] or "").strip().lower()
        unknown_impact += impact not in WINDOW_BY_IMPACT
        key = (day, event_slug(row["event_type"]))
        widest[key] = max(widest.get(key, 0), WINDOW_BY_IMPACT.get(impact, 0))
    if unreadable:
        warnings.append(f"{unreadable} events were left out because the date cannot be read.")
    if unknown_impact:
        warnings.append(f"{unknown_impact} events have no clear impact. They count as low.")
    data = [(pd.Timestamp(day), slug, -size, size) for (day, slug), size in sorted(widest.items())]
    return pd.DataFrame(data, columns=HOLIDAY_COLUMNS), warnings


def load_holidays(needed_until: date) -> pd.DataFrame:
    """Read the holiday file and make sure it still reaches far enough into the future."""
    frame = pd.read_csv(CSV_PATH, parse_dates=["ds"])[HOLIDAY_COLUMNS]
    if frame.duplicated(["ds", "holiday"]).any():
        raise TrainingStopped("The holiday file has the same holiday twice on one day.")
    if frame["ds"].max().date() < needed_until:
        raise TrainingStopped(f"The holiday file ends too early. It must reach {needed_until}. See docs/HOLIDAYS.md.")
    return frame


def join_holidays(holidays: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    parts = [part for part in (holidays, events) if not part.empty]
    if not parts:
        return pd.DataFrame(columns=HOLIDAY_COLUMNS)
    return pd.concat(parts, ignore_index=True).sort_values(["ds", "holiday"], ignore_index=True)
