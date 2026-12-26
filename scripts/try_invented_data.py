"""Run the whole job with invented data instead of the rooms in the database. For development only.

Dry run:       python scripts/try_invented_data.py --days 1100
Local model:   also set PUBLISH_TARGET=local:/full/path. The model is registered in the local database.
"""

import argparse
import dataclasses
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.config import load_config  # noqa: E402
from training.database import TrainerDatabase  # noqa: E402
from training.errors import TrainingStopped  # noqa: E402
from training.invented import InventedDatabase  # noqa: E402
from training.job import run_job  # noqa: E402
from training.publish import make_publisher  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Try the training job with invented data.")
    parser.add_argument("--days", type=int, default=1100)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    unused = {"SUPABASE_URL": "http://localhost", "SUPABASE_ANON_KEY": "none", "TRAINER_TOKEN": "none"}
    dry_run = not os.environ.get("PUBLISH_TARGET")
    try:
        cfg = load_config({**(unused if dry_run else {}), **os.environ, "DATA_IS_INVENTED": "true"})
        cfg = dataclasses.replace(cfg, max_rooms=60)
        database = InventedDatabase(cfg.now.date(), args.days, args.seed)
        if cfg.target == "local":
            database.register_model = TrainerDatabase(cfg).register_model  # type: ignore[method-assign]
        run_job(cfg, database, make_publisher(cfg))
    except TrainingStopped as stop:
        print(f"STOPPED: {stop}", file=sys.stderr)
        return stop.exit_code
    return 0


if __name__ == "__main__":
    sys.exit(main())
