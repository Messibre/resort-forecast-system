"""Ethiopian dates, Orthodox Easter, and the holiday list built from them.

Fixed holidays are written as Ethiopian dates and converted, so the years around the Ethiopian leap day are correct.
See docs/HOLIDAYS.md for the sources.
"""

import csv
import io
from datetime import date, timedelta
from pathlib import Path
from typing import NamedTuple

FIRST_YEAR, LAST_YEAR = 2023, 2030
COLUMNS = ["ds", "holiday", "name", "tentative", "lower_window", "upper_window", "source"]
CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "ethiopian_holidays.csv"

_JULIAN_DAY_OF_ORDINAL_ZERO = 1721425
_ETHIOPIAN_EPOCH = 1724221  # Julian day number of 1 Meskerem, year 1


def is_ethiopian_leap(year: int) -> bool:
    """True when the Ethiopian year ends with a sixth day in Pagumen."""
    return year % 4 == 3


def to_gregorian(year: int, month: int, day: int) -> date:
    """Turn an Ethiopian date (month 1-13) into a Gregorian date."""
    longest = 30 if month <= 12 else (6 if is_ethiopian_leap(year) else 5)
    if not (1 <= month <= 13 and 1 <= day <= longest):
        raise ValueError(f"Not an Ethiopian date: {year}-{month}-{day}")
    days = 365 * (year - 1) + year // 4 + 30 * (month - 1) + day - 1
    return date.fromordinal(_ETHIOPIAN_EPOCH + days - _JULIAN_DAY_OF_ORDINAL_ZERO)


def to_ethiopian(day: date) -> tuple[int, int, int]:
    """Turn a Gregorian date into (Ethiopian year, month, day)."""
    year = day.year - 7
    if day < to_gregorian(year, 1, 1):
        year -= 1
    month, rest = divmod((day - to_gregorian(year, 1, 1)).days, 30)
    return year, month + 1, rest + 1


def orthodox_easter(year: int) -> date:
    """Fasika: the Julian calendar Easter rule, then 13 days added (correct from 1900 to 2099)."""
    if not 1900 <= year <= 2099:
        raise ValueError("Only 1900 to 2099 are supported")
    a, b, c = year % 4, year % 7, year % 19
    d = (19 * c + 15) % 30
    e = (2 * a + 4 * b - d + 34) % 7
    month, day = divmod(d + e + 114, 31)
    return date(year, month, day + 1) + timedelta(days=13)


class Holiday(NamedTuple):
    day: date
    slug: str
    name: str
    tentative: bool
    source: str


PROCLAMATION = "Proclamation 1334/2024; date computed"
# Moon-based days that have already happened: the day Ethiopian news reported the celebration.
SEEN_ISLAMIC = {
    2023: ("04-21", "06-28", "09-27"),
    2024: ("04-10", "06-16", "09-15"),
    2025: ("03-30", "06-06", "09-05"),
    2026: ("03-20", "05-27", "08-25"),
}
# Days that have not happened yet: estimates from the Python package "holidays" 0.111. They can move by a day or so.
ESTIMATED_ISLAMIC = {
    2027: ("03-09", "05-16", "08-14"),
    2028: ("02-26", "05-05", "08-03"),
    2029: ("02-14", "04-24", "07-24"),
    2030: ("02-04", "04-13", "07-13"),
}
ISLAMIC_NAMES = [("eid_al_fitr", "Eid al-Fitr"), ("eid_al_adha", "Eid al-Adha (Arefa)"), ("mawlid", "Mawlid")]


def holidays_of_year(year: int) -> list[Holiday]:
    """All public holidays in one Gregorian year, in date order."""
    autumn = year - 7  # the Ethiopian year that starts in this Gregorian year
    spring = autumn - 1  # the Ethiopian year already running in January
    # Genna is 29 Tahsas, but 28 Tahsas after a leap day, so it stays on 7 January.
    genna_day = 28 if is_ethiopian_leap(spring - 1) else 29
    easter = orthodox_easter(year)
    rows = [
        Holiday(to_gregorian(spring, 4, genna_day), "genna", "Genna (Christmas)", False, PROCLAMATION),
        Holiday(to_gregorian(spring, 5, 11), "timkat", "Timkat (Epiphany)", False, PROCLAMATION),
        Holiday(to_gregorian(spring, 6, 23), "adwa_victory_day", "Adwa Victory Day", False, PROCLAMATION),
        Holiday(easter - timedelta(days=2), "siklet", "Siklet (Good Friday)", False, PROCLAMATION),
        Holiday(easter, "fasika", "Fasika (Easter)", False, PROCLAMATION),
        Holiday(date(year, 5, 1), "labour_day", "Labour Day", False, PROCLAMATION),
        Holiday(to_gregorian(spring, 8, 27), "patriots_victory_day", "Patriots' Victory Day", False, PROCLAMATION),
        Holiday(to_gregorian(autumn, 1, 1), "ethiopian_new_year", "Enkutatash (New Year)", False, PROCLAMATION),
        Holiday(to_gregorian(autumn, 1, 17), "meskel", "Meskel", False, PROCLAMATION),
    ]
    if year <= 2024:  # not on the list of Proclamation 1334/2024, which came after 28 May 2024
        rows.append(
            Holiday(to_gregorian(spring, 9, 20), "derg_downfall_day", "Derg Downfall Day", False,
                    "Public holiday until 2024; date computed")
        )  # fmt: skip
    seen = year in SEEN_ISLAMIC
    dates = SEEN_ISLAMIC[year] if seen else ESTIMATED_ISLAMIC[year]
    source = "Celebration reported in Ethiopian news" if seen else "Estimate (moon based); package holidays 0.111"
    for (slug, name), text in zip(ISLAMIC_NAMES, dates, strict=True):
        rows.append(Holiday(date.fromisoformat(f"{year}-{text}"), slug, name, not seen, source))
    return sorted(rows)


def build_csv(first: int = FIRST_YEAR, last: int = LAST_YEAR) -> str:
    """The full text of data/ethiopian_holidays.csv."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(COLUMNS)
    for year in range(first, last + 1):
        for h in holidays_of_year(year):
            writer.writerow([h.day, h.slug, h.name, str(h.tentative).lower(), 0, 0, h.source])
    return out.getvalue()
