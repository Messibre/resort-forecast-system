"""Settings, read once from the environment."""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

from .errors import TrainingStopped

RESORT_ZONE = ZoneInfo("Africa/Addis_Ababa")
TRUE_WORDS, FALSE_WORDS = ("1", "true", "yes"), ("", "0", "false", "no")


def is_local_url(url: str) -> bool:
    return urlparse(url).hostname in ("localhost", "127.0.0.1", "::1")


@dataclass(frozen=True)
class Config:
    supabase_url: str
    anon_key: str = field(repr=False)
    trainer_token: str = field(repr=False)
    target: str = "dry-run"  # "dry-run", "huggingface" or "local"
    local_folder: Path | None = None
    hf_repo: str | None = None
    hf_token: str | None = field(default=None, repr=False)
    allow_public_repo: bool = False
    api_url: str | None = None
    reload_token: str | None = field(default=None, repr=False)
    max_rooms: int | None = None
    horizon_days: int | None = None
    data_is_invented: bool = False
    git_commit: str | None = None
    now: datetime = field(default_factory=lambda: datetime.now(RESORT_ZONE))


def load_config(env: Mapping[str, str] | None = None) -> Config:
    source = os.environ if env is None else env

    def get(name: str) -> str | None:
        return (source.get(name) or "").strip() or None

    def flag(name: str) -> bool:
        word = (get(name) or "").lower()
        if word not in TRUE_WORDS + FALSE_WORDS:
            raise TrainingStopped(f"{name} must be true or false.")
        return word in TRUE_WORDS

    def number(name: str, low: int, high: int) -> int | None:
        text = get(name)
        if text is None:
            return None
        if not text.isdecimal() or not low <= int(text) <= high:
            raise TrainingStopped(f"{name} must be a whole number from {low} to {high}.")
        return int(text)

    needed = ["SUPABASE_URL", "SUPABASE_ANON_KEY", "TRAINER_TOKEN"]
    target, folder = get("PUBLISH_TARGET") or "dry-run", None
    if target.startswith("local:"):
        folder = Path(target.removeprefix("local:"))
        target = "local"
        if not folder.is_absolute():
            raise TrainingStopped("PUBLISH_TARGET=local: needs a full path, for example local:/tmp/models.")
    elif target == "huggingface":
        needed += ["HF_TOKEN", "HF_REPO_ID", "API_URL", "RELOAD_TOKEN"]
    elif target != "dry-run":
        raise TrainingStopped("PUBLISH_TARGET must be dry-run, huggingface or local:/full/path.")
    missing = [name for name in needed if not get(name)]
    if missing:
        raise TrainingStopped("Missing settings: " + ", ".join(missing))

    cfg = Config(
        supabase_url=str(get("SUPABASE_URL")).rstrip("/"),
        anon_key=str(get("SUPABASE_ANON_KEY")),
        trainer_token=str(get("TRAINER_TOKEN")),
        target=target,
        local_folder=folder,
        hf_repo=get("HF_REPO_ID"),
        hf_token=get("HF_TOKEN"),
        allow_public_repo=flag("ALLOW_PUBLIC_MODEL_REPO"),
        api_url=(get("API_URL") or "").rstrip("/") or None,
        reload_token=get("RELOAD_TOKEN"),
        max_rooms=number("MAX_ROOMS", 1, 5000),
        horizon_days=number("HORIZON_DAYS", 7, 90),
        data_is_invented=flag("DATA_IS_INVENTED"),
        git_commit=get("GITHUB_SHA"),
    )
    for name, url in (("SUPABASE_URL", cfg.supabase_url), ("API_URL", cfg.api_url)):
        if url and urlparse(url).scheme != "https" and not is_local_url(url):
            raise TrainingStopped(f"{name} must start with https://.")
        if url and target == "local" and not is_local_url(url):
            raise TrainingStopped(f"A local model can only be used with a local server, but {name} is not local.")
    if cfg.data_is_invented and target == "huggingface":
        raise TrainingStopped("A model made from invented data is never published to Hugging Face.")
    return cfg
