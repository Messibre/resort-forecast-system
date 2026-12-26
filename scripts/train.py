"""Train the forecast model. Without PUBLISH_TARGET this is a dry run: it publishes nothing."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.config import load_config  # noqa: E402
from training.database import TrainerDatabase  # noqa: E402
from training.errors import TrainingStopped  # noqa: E402
from training.job import run_job  # noqa: E402
from training.publish import make_publisher  # noqa: E402


def main() -> int:
    try:
        cfg = load_config()
        run_job(cfg, TrainerDatabase(cfg), make_publisher(cfg))
    except TrainingStopped as stop:
        print(f"STOPPED: {stop}", file=sys.stderr)
        return stop.exit_code
    return 0


if __name__ == "__main__":
    sys.exit(main())
