"""Invented resort data for tests and local tries. It is not based on any real numbers."""

import math
from datetime import date, timedelta
from typing import Any

import numpy as np

from .ethiopian_calendar import holidays_of_year

ROOMS = 60
EVENT_KINDS = [("wedding", "high", 10), ("conference", "medium", 7)]


class InventedDatabase:
    """Rooms for the days before `today`: a week pattern, a year pattern, holidays, events and random noise."""

    def __init__(self, today: date, days: int, seed: int = 7):
        rng = np.random.default_rng(seed)
        first = today - timedelta(days=days)
        holidays = {h.day for year in range(first.year, today.year + 1) for h in holidays_of_year(year)}
        self.registered: list[dict[str, Any]] = []
        self._events: list[dict[str, Any]] = []
        self._rows: list[dict[str, Any]] = []
        boost: dict[date, float] = {}
        for i in range(days + 60):
            if rng.random() < 0.05:
                kind, impact, size = EVENT_KINDS[int(rng.integers(len(EVENT_KINDS)))]
                day = first + timedelta(days=i)
                boost[day] = size
                self._events.append(
                    {
                        "date": day.isoformat(),
                        "event_name": f"Invented {kind}",
                        "event_type": kind,
                        "expected_impact": impact,
                    }
                )
        for i in range(days):
            day = first + timedelta(days=i)
            week = (0, -2, -1, 0, 6, 12, 7)[day.weekday()]
            year = 5 * math.sin(2 * math.pi * day.timetuple().tm_yday / 365.25)
            rooms = 28 + week + year + boost.get(day, 0) + (8 if day in holidays else 0) + rng.normal(0, 3)
            self._rows.append({"date": day.isoformat(), "rooms_sold": int(min(ROOMS, max(0, round(rooms))))})

    def occupancy(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self._rows]

    def events(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self._events]

    def register_model(self, row: dict[str, Any]) -> None:
        self.registered.append(row)
