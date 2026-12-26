"""The whole job, step by step: read, check, test, decide, train, publish."""

from datetime import timedelta
from typing import Any

import pandas as pd

from . import artifact, backtest, data
from . import model as prophet_model
from .artifact import Artifact
from .config import Config
from .database import Database
from .errors import ModelRefused, TrainingStopped
from .ethiopian_calendar import CSV_PATH
from .publish import Publisher
from .reload_api import reload_api

INVENTED_NOTE = "INVENTED DATA: these numbers only show that the job works. They say nothing about real accuracy."


def describe(metrics: dict[str, Any]) -> list[str]:
    """Plain lines for the log."""
    lines = [INVENTED_NOTE] if metrics.get("data_is_invented") else []
    lines.append(
        f"Tests: {metrics['folds']} times {metrics['horizon_days']} days, {metrics['test_from']} to {metrics['test_to']}."
    )
    lines.append(f"Model: error {metrics['wape']:.1%} (WAPE), {metrics['mae']} rooms a day (MAE).")
    for name, s in metrics["baselines"].items():
        lines.append(f"{name}: error {s['wape']:.1%}, {s['mae']} rooms a day.")
    if backtest.LAST_YEAR not in metrics["baselines"]:
        lines.append(f"{backtest.LAST_YEAR}: not enough history to compare.")
    lines.append(f"The 80% range held the real number on {metrics['coverage']:.0%} of the days.")
    lines.append(
        f"Yearly pattern: {'used' if metrics['yearly_pattern'] else 'not used, there is less than two years of data'}."
    )
    lines.append(metrics["events_note"])
    return lines


def events_note(m: dict[str, Any]) -> str:
    """What holidays and events add, in one sentence each."""

    def change(before: float, after: float) -> str:
        points = (before - after) * 100
        if abs(points) < 0.05:
            return "change nothing"
        return f"{'lower' if points > 0 else 'raise'} the error by {abs(points):.1f} points"

    plain, holidays, full = m["without_holidays_and_events"]["wape"], m["without_events"]["wape"], m["wape"]
    first = f"Holidays {change(plain, holidays)} ({m['holiday_days_in_test']} holidays in the test days)."
    if not m["event_days_in_test"]:
        return f"{first} There were no events in the test days, so their value is not known."
    return f"{first} Events {change(holidays, full)} ({m['event_days_in_test']} event days in the test days)."


def run_job(cfg: Config, database: Database, publisher: Publisher | None) -> Artifact:
    today = cfg.now.date()
    history, report = data.check_occupancy(database.occupancy(), today, cfg.max_rooms)
    events, event_warnings = data.check_events(database.events())
    warnings = report.warnings + event_warnings
    print(f"Read {len(history)} usable days and {len(events)} events.")
    for text in warnings:
        print(f"Warning: {text}")
    if report.problems:
        raise TrainingStopped("The data has serious problems. Nothing was published.\n- " + "\n- ".join(report.problems))
    holidays = data.load_holidays(today + timedelta(days=data.MIN_FUTURE_HOLIDAY_DAYS))

    horizon = cfg.horizon_days or backtest.default_horizon(history)
    metrics = backtest.run(history, holidays, events, horizon, cfg.max_rooms)
    metrics["events_note"] = events_note(metrics)
    metrics["data_warnings"] = warnings
    if cfg.data_is_invented:
        metrics["data_is_invented"] = True
    for line in describe(metrics):
        print(line)
    reasons = backtest.reasons_to_refuse(metrics)
    if reasons:
        raise ModelRefused("The new model is not good enough. Nothing was published.\n- " + "\n- ".join(reasons))

    model = prophet_model.train(history, data.join_holidays(holidays, events), metrics["yearly_pattern"])
    raw = prophet_model.to_json(model)
    prophet_model.check_future(prophet_model.from_json(raw), pd.Timestamp(today))
    result = artifact.build(
        raw,
        cfg.now,
        history["ds"].min().date().isoformat(),
        history["ds"].max().date().isoformat(),
        len(history),
        metrics,
        artifact.environment(artifact.sha256(CSV_PATH.read_bytes()), cfg.git_commit),
    )
    if publisher is None:
        print(f"Dry run: model {result.version} passed the tests. Nothing was published.")
        return result

    place = publisher.publish(result)
    database.register_model({**result.details, **place._asdict(), "file_path": result.model_path})
    print(f"Stored and registered model {result.version}.")
    if cfg.api_url and cfg.reload_token:
        reload_api(cfg.api_url, cfg.reload_token, result.version)
        print("The API uses the new model.")
    else:
        print("The API was not told, because API_URL or RELOAD_TOKEN is not set.")
    return result
