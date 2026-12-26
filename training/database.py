"""Database access with the trainer's own login. It can read two tables and register a model. Nothing else."""

from typing import Any, Protocol

import httpx
from postgrest import SyncPostgrestClient
from postgrest.exceptions import APIError
from postgrest.types import ReturnMethod

from .config import Config
from .errors import TrainingStopped

PAGE_SIZE = 1000
OCCUPANCY_COLUMNS = ("date", "rooms_sold")
EVENT_COLUMNS = ("date", "event_name", "event_type", "expected_impact")
Row = dict[str, Any]


class Database(Protocol):
    def occupancy(self) -> list[Row]: ...
    def events(self) -> list[Row]: ...
    def register_model(self, row: Row) -> None: ...


class TrainerDatabase:
    def __init__(self, cfg: Config, page_size: int = PAGE_SIZE, http_client: httpx.Client | None = None):
        self._page_size = page_size
        self._client = SyncPostgrestClient(
            f"{cfg.supabase_url}/rest/v1",
            headers={"apikey": cfg.anon_key, "Authorization": f"Bearer {cfg.trainer_token}"},
            timeout=None if http_client else 60,
            http_client=http_client,
        )

    def _read_all(self, table: str, columns: tuple[str, ...]) -> list[Row]:
        """Read every row, page by page. The server may send less than asked, so stop only at an empty page.

        Sorting by every column gives the pages a fixed order.
        """
        rows: list[Row] = []
        try:
            while True:
                query = self._client.from_(table).select(*columns)
                for column in columns:
                    query = query.order(column)
                page = query.range(len(rows), len(rows) + self._page_size - 1).execute().data
                if not page:
                    return rows
                rows.extend(dict(row) for row in page)  # type: ignore[arg-type]
        except APIError as exc:
            hint = (
                " Check that TRAINER_TOKEN is right and not expired."
                if exc.code in ("42501", "PGRST301", "PGRST303")
                else ""
            )
            raise TrainingStopped(f"The database refused to read {table} (code {exc.code}).{hint}") from exc
        except httpx.HTTPError as exc:
            raise TrainingStopped(f"Could not reach the database to read {table} ({type(exc).__name__}).") from exc

    def occupancy(self) -> list[Row]:
        return self._read_all("daily_occupancy", OCCUPANCY_COLUMNS)

    def events(self) -> list[Row]:
        return self._read_all("events", EVENT_COLUMNS)

    def register_model(self, row: Row) -> None:
        try:
            # "minimal": the trainer may not read back every column.
            self._client.from_("model_versions").insert(row, returning=ReturnMethod.minimal).execute()
        except APIError as exc:
            raise TrainingStopped(f"The database refused the new model row (code {exc.code}).") from exc
        except httpx.HTTPError as exc:
            raise TrainingStopped(f"Could not reach the database to save the model row ({type(exc).__name__}).") from exc
