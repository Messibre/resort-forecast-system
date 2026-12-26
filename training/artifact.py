"""What is published: model.json and metadata.json."""

import hashlib
import json
import platform
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import version as package_version
from typing import Any

PACKAGES = ("prophet", "pandas", "numpy", "cmdstanpy")


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def environment(holidays_sha: str, git_commit: str | None) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "packages": {name: package_version(name) for name in PACKAGES},
        "holidays_sha256": holidays_sha,
        "git_commit": git_commit,
    }


@dataclass(frozen=True)
class Artifact:
    version: str
    model: bytes
    details: dict[str, Any]  # the model_versions columns that do not depend on where the file is stored

    @property
    def folder(self) -> str:
        return f"versions/{self.version}"

    @property
    def model_path(self) -> str:
        return f"{self.folder}/model.json"

    def files(self) -> dict[str, bytes]:
        metadata = json.dumps(self.details, indent=2, sort_keys=True, allow_nan=False).encode() + b"\n"
        return {self.model_path: self.model, f"{self.folder}/metadata.json": metadata}


def build(
    model: bytes,
    trained_at: datetime,
    data_from: str,
    data_to: str,
    row_count: int,
    metrics: dict[str, Any],
    env: dict[str, Any],
) -> Artifact:
    digest = sha256(model)
    version = f"{trained_at:%Y%m%d-%H%M%S}-{digest[:8]}"
    details = {
        "version": version,
        "sha256": digest,
        "trained_at": trained_at.isoformat(),
        "data_from": data_from,
        "data_to": data_to,
        "row_count": row_count,
        "metrics": metrics,
        "environment": env,
    }
    return Artifact(version, model, details)
