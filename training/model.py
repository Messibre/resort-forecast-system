"""The Prophet model: train, forecast, save as JSON, read back."""

import logging
import math

import numpy as np
import pandas as pd

logging.getLogger("prophet.plot").setLevel(logging.CRITICAL)
logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)

from prophet import Prophet  # noqa: E402
from prophet.serialize import model_from_json, model_to_json  # noqa: E402

from .errors import TrainingStopped  # noqa: E402

SEED = 0
INTERVAL = 0.8
YEARLY_NEEDS_DAYS = 730


def train(history: pd.DataFrame, holidays: pd.DataFrame, yearly: bool) -> Prophet:
    model = Prophet(
        holidays=None if holidays.empty else holidays,
        yearly_seasonality=yearly,
        weekly_seasonality=True,
        daily_seasonality=False,
        interval_width=INTERVAL,
    )
    model.fit(history[["ds", "y"]], seed=SEED)
    return model


def forecast(model: Prophet, days: pd.Series, max_rooms: int | None = None) -> pd.DataFrame:
    """Columns ds, yhat, yhat_lower, yhat_upper. Never below zero, never above the number of rooms."""
    np.random.seed(SEED)  # the range is simulated
    columns = ["yhat", "yhat_lower", "yhat_upper"]
    out = model.predict(pd.DataFrame({"ds": days.to_numpy()}))[["ds", *columns]]
    out[columns] = out[columns].clip(lower=0, upper=max_rooms)
    return out


def check_future(model: Prophet, start: pd.Timestamp, days: int = 400) -> None:
    """The API makes the same test before it uses a model."""
    values = forecast(model, pd.Series(pd.date_range(start, periods=days)))[["yhat", "yhat_lower", "yhat_upper"]]
    if not all(math.isfinite(v) for v in values.to_numpy().ravel()) or not 0 < values["yhat"].max() <= 20000:
        raise TrainingStopped("The final model gives impossible numbers for the next 400 days.")


def to_json(model: Prophet) -> bytes:
    return str(model_to_json(model)).encode()


def from_json(raw: bytes) -> Prophet:
    return model_from_json(raw.decode())
