"""Where the model goes. A publisher stores the files and says exactly where they are."""

import hashlib
import os
import tempfile
from pathlib import Path
from typing import NamedTuple, Protocol

from .artifact import Artifact, sha256
from .config import Config
from .errors import TrainingStopped


class Location(NamedTuple):
    hf_repo: str
    hf_revision: str


class Publisher(Protocol):
    def publish(self, artifact: Artifact) -> Location: ...


class LocalPublisher:
    """For development: <folder>/<revision>/versions/<version>/model.json. The revision comes from the content."""

    def __init__(self, folder: Path):
        self._folder = folder

    def publish(self, artifact: Artifact) -> Location:
        files = artifact.files()
        digest = hashlib.sha256()
        for name, raw in sorted(files.items()):
            digest.update(f"{name}\0{sha256(raw)}\0".encode())
        revision = digest.hexdigest()[:40]
        final = self._folder / revision
        if not final.exists():
            self._folder.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=self._folder) as temp:
                for name, raw in files.items():
                    path = Path(temp) / "new" / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(raw)
                os.rename(Path(temp) / "new", final)
        return Location(f"local:{self._folder}", revision)


class HuggingFacePublisher:
    """Uploads both files in one commit and keeps the commit id."""

    def __init__(self, repo: str, token: str, allow_public: bool = False):
        self._repo, self._token, self._allow_public = repo, token, allow_public

    def publish(self, artifact: Artifact) -> Location:
        from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

        api = HfApi(token=self._token)
        try:
            private = api.repo_info(self._repo, repo_type="model").private
        except Exception as exc:
            raise TrainingStopped(f"Could not open the Hugging Face repository ({type(exc).__name__}).") from exc
        if not private and not self._allow_public:
            raise TrainingStopped(
                "The Hugging Face repository is public, and the model file holds the full room history. "
                "Make the repository private. Nothing was published."
            )
        try:
            commit = api.create_commit(
                self._repo,
                [CommitOperationAdd(path_in_repo=n, path_or_fileobj=raw) for n, raw in artifact.files().items()],
                commit_message=f"Model {artifact.version}",
                repo_type="model",
            )
            stored = hf_hub_download(self._repo, artifact.model_path, revision=commit.oid, token=self._token)
        except Exception as exc:
            raise TrainingStopped(f"The upload to Hugging Face failed ({type(exc).__name__}).") from exc
        if sha256(Path(stored).read_bytes()) != artifact.details["sha256"]:
            raise TrainingStopped("The uploaded model is not the same as the trained model. It was not registered.")
        return Location(self._repo, commit.oid)


def make_publisher(cfg: Config) -> Publisher | None:
    """None means a dry run."""
    if cfg.target == "local" and cfg.local_folder:
        return LocalPublisher(cfg.local_folder)
    if cfg.target == "huggingface" and cfg.hf_repo and cfg.hf_token:
        return HuggingFacePublisher(cfg.hf_repo, cfg.hf_token, cfg.allow_public_repo)
    return None
