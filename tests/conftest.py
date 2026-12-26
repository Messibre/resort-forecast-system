import dataclasses
from datetime import date, datetime

import pytest

from training.config import RESORT_ZONE, Config

TODAY = date(2026, 12, 26)


@pytest.fixture
def cfg() -> Config:
    now = datetime(2026, 12, 26, 9, 0, tzinfo=RESORT_ZONE)
    return Config("http://localhost:1", "anon", "token", max_rooms=60, data_is_invented=True, now=now)


@pytest.fixture
def change():
    return dataclasses.replace
