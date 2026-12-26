"""Asks the API to check and use the new model. The free server may sleep, so the first tries can fail."""

import time
from collections.abc import Callable

import httpx

from .errors import TrainingStopped

WAITS = (5, 15, 30, 60, 60)  # seconds between tries
TIMEOUT = httpx.Timeout(180, connect=60)  # the API downloads the model and makes a test forecast


def reload_api(
    api_url: str, token: str, version: str, client: httpx.Client | None = None, sleep: Callable[[float], None] = time.sleep
) -> None:
    http = client or httpx.Client(timeout=TIMEOUT)
    last = ""
    for wait in (*WAITS, None):
        try:
            answer = http.post(f"{api_url}/model/reload", json={"version": version}, headers={"X-Api-Token": token})
            if answer.is_success:
                return
            last = f"status {answer.status_code}"
            if answer.status_code == 422:
                raise TrainingStopped(f"The API refused model {version} and keeps the last good model.{_message(answer)}")
            if answer.status_code in (401, 403):
                raise TrainingStopped("The API did not accept RELOAD_TOKEN. The old model stays in use.")
            if answer.status_code < 500 and answer.status_code != 429:
                raise TrainingStopped(f"The API could not use model {version} ({last}). The old model stays in use.")
        except httpx.TransportError as exc:
            last = type(exc).__name__
        if wait is not None:
            print(f"The API is not ready ({last}). Trying again in {wait} seconds.")
            sleep(wait)
    raise TrainingStopped(
        f"The API did not answer ({last}). Model {version} is stored but not in use. The owner can turn it on in Settings."
    )


def _message(answer: httpx.Response) -> str:
    try:
        return f" Reason: {answer.json()['error']['message']}"
    except (ValueError, KeyError, TypeError):
        return ""
