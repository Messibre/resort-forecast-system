import json
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
from conftest import TODAY

from training import artifact, backtest, data
from training import model as prophet_model
from training.config import load_config
from training.errors import ModelRefused, TrainingStopped
from training.invented import InventedDatabase
from training.job import run_job
from training.publish import HuggingFacePublisher, LocalPublisher, make_publisher
from training.reload_api import reload_api


def test_dry_run_publishes_nothing(cfg, capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    database = InventedDatabase(TODAY, 1100)
    result = run_job(cfg, database, make_publisher(cfg))
    assert database.registered == [] and list(tmp_path.iterdir()) == []
    text = capsys.readouterr().out
    assert "Dry run" in text and "INVENTED DATA" in text
    assert result.details["metrics"]["data_is_invented"] is True


def test_local_publish_round_trip(cfg, tmp_path):
    database = InventedDatabase(TODAY, 200)
    result = run_job(cfg, database, LocalPublisher(tmp_path))
    [row] = database.registered
    raw = (Path(row["hf_repo"].removeprefix("local:")) / row["hf_revision"] / row["file_path"]).read_bytes()
    assert artifact.sha256(raw) == row["sha256"]
    assert row["file_path"] == f"versions/{row['version']}/model.json"
    # Exactly the columns the trainer role may insert.
    assert set(row) == {
        "version", "hf_repo", "hf_revision", "file_path", "sha256", "trained_at",
        "data_from", "data_to", "row_count", "metrics", "environment",
    }  # fmt: skip
    metadata = json.loads((tmp_path / row["hf_revision"] / result.folder / "metadata.json").read_text())
    assert metadata["sha256"] == row["sha256"] and metadata["environment"]["packages"]["prophet"] == "1.6.0"
    assert b"Invented wedding" not in raw
    model = prophet_model.from_json(raw)
    assert model.holidays["ds"].max() >= pd.Timestamp(TODAY) + pd.Timedelta(days=400)


def test_json_gives_the_same_forecast():
    rows, _ = data.check_occupancy(InventedDatabase(TODAY, 150).occupancy(), TODAY, 60)
    model = prophet_model.train(rows, data.load_holidays(TODAY), yearly=False)
    days = pd.Series(pd.date_range(TODAY, periods=60))
    before = prophet_model.forecast(model, days, 60)
    after = prophet_model.forecast(prophet_model.from_json(prophet_model.to_json(model)), days, 60)
    columns = ["yhat", "yhat_lower", "yhat_upper"]
    np.testing.assert_allclose(before[columns], after[columns], rtol=1e-9)
    assert before["yhat_upper"].max() <= 60


def test_bad_model_is_refused_and_nothing_is_stored(cfg, tmp_path, monkeypatch):
    def bad(train, used, yearly, days, cap):
        return pd.DataFrame({"yhat": [1.0] * len(days), "yhat_lower": 0.0, "yhat_upper": 2.0})

    real = backtest.run
    monkeypatch.setattr(backtest, "run", lambda *args: real(*args, forecaster=bad))
    database = InventedDatabase(TODAY, 200)
    with pytest.raises(ModelRefused, match="Nothing was published") as stop:
        run_job(cfg, database, LocalPublisher(tmp_path))
    assert stop.value.exit_code == 2
    assert database.registered == [] and list(tmp_path.iterdir()) == []


def test_bad_data_stops_before_training(cfg, tmp_path):
    database = InventedDatabase(TODAY, 200)
    database._rows[4]["rooms_sold"] = -3
    with pytest.raises(TrainingStopped, match="below zero"):
        run_job(cfg, database, LocalPublisher(tmp_path))


def make_artifact():
    return artifact.build(b"{}", pd.Timestamp("2026-12-26", tz="UTC"), "2026-01-01", "2026-12-25", 1, {}, {})


@pytest.mark.parametrize("private", [True, False])
def test_hugging_face(monkeypatch, tmp_path, private):
    """Uses a fake Hugging Face. Nothing goes over the network."""
    import huggingface_hub

    commits = []

    class FakeApi:
        def __init__(self, token):
            assert token == "secret"

        def repo_info(self, repo, repo_type):
            return type("Info", (), {"private": private})

        def create_commit(self, repo, operations, commit_message, repo_type):
            commits.append([op.path_in_repo for op in operations])
            return type("Commit", (), {"oid": "a" * 40})

    def fake_download(repo, path, revision, token):
        assert revision == "a" * 40
        (tmp_path / "m.json").write_bytes(b"{}")
        return str(tmp_path / "m.json")

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    item = make_artifact()
    if private:
        assert HuggingFacePublisher("me/repo", "secret").publish(item) == ("me/repo", "a" * 40)
        assert commits == [[item.model_path, f"{item.folder}/metadata.json"]]
    else:
        with pytest.raises(TrainingStopped, match="public"):
            HuggingFacePublisher("me/repo", "secret").publish(item)
        assert commits == []


def server(*answers):
    waiting = list(answers)

    def handle(request):
        assert request.headers["x-api-token"] == "t"
        assert json.loads(request.content) == {"version": "v1"}
        answer = waiting.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    return httpx.Client(transport=httpx.MockTransport(handle)), waiting


def test_reload_waits_for_a_sleeping_server():
    client, left = server(httpx.ConnectTimeout("x"), httpx.Response(502), httpx.Response(200, json={"ok": True}))
    waits = []
    reload_api("https://api.test", "t", "v1", client, waits.append)
    assert waits == [5, 15] and left == []


def test_reload_refused_stops_at_once():
    body = {"error": {"code": "invalid", "message": "The model was refused: too odd."}}
    with pytest.raises(TrainingStopped, match="too odd"):
        reload_api(
            "https://api.test", "t", "v1", server(httpx.Response(422, json=body))[0], lambda _: pytest.fail("no wait")
        )
    with pytest.raises(TrainingStopped, match="RELOAD_TOKEN"):
        reload_api("https://api.test", "t", "v1", server(httpx.Response(401))[0], lambda _: pytest.fail("no wait"))
    with pytest.raises(TrainingStopped, match="did not answer"):
        reload_api("https://api.test", "t", "v1", server(*[httpx.Response(503)] * 6)[0], lambda _: None)


BASE = {"SUPABASE_URL": "https://db.test", "SUPABASE_ANON_KEY": "a", "TRAINER_TOKEN": "t"}
FULL = {**BASE, "HF_TOKEN": "h", "HF_REPO_ID": "me/repo", "API_URL": "https://api.test", "RELOAD_TOKEN": "r"}


def test_settings():
    assert make_publisher(load_config(BASE)) is None  # the default is a dry run
    assert isinstance(make_publisher(load_config({**FULL, "PUBLISH_TARGET": "huggingface"})), HuggingFacePublisher)
    for env, text in [
        ({}, "Missing settings"),
        ({**BASE, "PUBLISH_TARGET": "huggingface"}, "HF_TOKEN"),
        ({**BASE, "PUBLISH_TARGET": "typo"}, "PUBLISH_TARGET"),
        ({**BASE, "PUBLISH_TARGET": "local:/tmp/x"}, "local server"),
        ({**BASE, "SUPABASE_URL": "http://db.test"}, "https"),
        ({**BASE, "MAX_ROOMS": "many"}, "MAX_ROOMS"),
        ({**BASE, "DATA_IS_INVENTED": "maybe"}, "true or false"),
        ({**FULL, "PUBLISH_TARGET": "huggingface", "DATA_IS_INVENTED": "true"}, "invented"),
    ]:
        with pytest.raises(TrainingStopped, match=text):
            load_config(env)
    assert "secret-value" not in repr(load_config({**BASE, "TRAINER_TOKEN": "secret-value"}))
