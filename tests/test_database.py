import json

import httpx
import pytest

from training.database import TrainerDatabase
from training.errors import TrainingStopped


def fake_server(rows, cap, seen):
    """Acts like PostgREST: never sends more than `cap` rows."""

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        start, size = int(request.url.params.get("offset", 0)), int(request.url.params["limit"])
        return httpx.Response(200, json=rows[start : start + min(size, cap)])

    return httpx.Client(transport=httpx.MockTransport(handle))


@pytest.mark.parametrize("cap", [1000, 400])
def test_reads_all_pages_even_when_the_server_sends_less(cfg, cap):
    rows, seen = [{"date": str(i), "rooms_sold": i} for i in range(2300)], []
    assert TrainerDatabase(cfg, http_client=fake_server(rows, cap, seen)).occupancy() == rows
    params = seen[0].url.params
    assert params["select"] == "date,rooms_sold"
    assert params["order"].startswith("date")
    assert seen[0].url.path == "/rest/v1/daily_occupancy"
    assert seen[0].headers["apikey"] == "anon"
    assert seen[0].headers["authorization"] == "Bearer token"


def test_exactly_one_full_page(cfg):
    rows = [{"date": str(i), "rooms_sold": i} for i in range(1000)]
    assert len(TrainerDatabase(cfg, http_client=fake_server(rows, 1000, [])).occupancy()) == 1000


def test_refused_login_is_a_plain_message(cfg):
    body = {"code": "42501", "message": "permission denied", "details": None, "hint": None}
    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(401, json=body)))
    with pytest.raises(TrainingStopped, match="TRAINER_TOKEN"):
        TrainerDatabase(cfg, http_client=client).events()


def test_register_does_not_ask_for_the_row_back(cfg):
    seen = []

    def handle(request):
        seen.append(request)
        return httpx.Response(201)

    TrainerDatabase(cfg, http_client=httpx.Client(transport=httpx.MockTransport(handle))).register_model({"version": "a"})
    assert "return=minimal" in seen[0].headers["prefer"]
    assert json.loads(seen[0].content) == {"version": "a"}
