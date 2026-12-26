import csv
from collections import Counter
from datetime import date, timedelta

import holidays as other_package
import pytest

from training.ethiopian_calendar import (
    CSV_PATH,
    build_csv,
    holidays_of_year,
    orthodox_easter,
    to_ethiopian,
    to_gregorian,
)

ROWS = list(csv.DictReader(CSV_PATH.open(encoding="utf-8")))
DAYS = {(row["holiday"], row["ds"][:4]): row["ds"][5:] for row in ROWS}


def test_file_is_what_the_generator_makes():
    assert CSV_PATH.read_text(encoding="utf-8") == build_csv()


def test_no_duplicates_and_every_holiday_once_a_year():
    assert max(Counter((row["ds"], row["holiday"]) for row in ROWS).values()) == 1
    for year in range(2023, 2031):
        slugs = [row["holiday"] for row in ROWS if row["ds"].startswith(str(year))]
        assert len(slugs) == len(set(slugs)) == (13 if year <= 2024 else 12)


@pytest.mark.parametrize("year", range(2023, 2031))
def test_fixed_days_around_the_leap_day(year):
    before_leap, leap = year in (2023, 2027), year in (2024, 2028)
    assert DAYS["ethiopian_new_year", str(year)] == ("09-12" if before_leap else "09-11")
    assert DAYS["meskel", str(year)] == ("09-28" if before_leap else "09-27")
    assert DAYS["timkat", str(year)] == ("01-20" if leap else "01-19")
    assert DAYS["genna", str(year)] == "01-07"
    assert DAYS["adwa_victory_day", str(year)] == "03-02"
    assert DAYS["patriots_victory_day", str(year)] == "05-05"
    assert DAYS["labour_day", str(year)] == "05-01"


def test_converter_known_days_and_round_trip():
    assert to_gregorian(2000, 1, 1) == date(2007, 9, 12)  # the Ethiopian millennium
    assert to_ethiopian(date(2023, 9, 11)) == (2015, 13, 6)
    with pytest.raises(ValueError):
        to_gregorian(2016, 13, 6)
    day = date(2019, 1, 1)
    while day.year < 2033:
        assert to_gregorian(*to_ethiopian(day)) == day
        day += timedelta(days=1)


def test_easter_known_days():
    known = {2022: "04-24", 2023: "04-16", 2024: "05-05", 2025: "04-20", 2026: "04-12", 2027: "05-02"}
    assert {y: orthodox_easter(y).strftime("%m-%d") for y in known} == known


def test_all_days_match_an_independent_package():
    ours = {h.day for year in range(2023, 2031) for h in holidays_of_year(year)}
    assert ours == set(other_package.country_holidays("ET", years=range(2023, 2031)))


def test_only_future_moon_days_are_tentative():
    for row in ROWS:
        moon = row["holiday"] in ("eid_al_fitr", "eid_al_adha", "mawlid")
        assert (row["tentative"] == "true") == (moon and row["ds"] >= "2027")
