# Gezana Solution: model training

This repository trains the forecast of rooms sold per day. It is one of three:

| Repository | What it does |
|---|---|
| `kuriftu-resort` | The website |
| `prediction-api` | The API. It loads the model made here. Its `docs/CONTRACT.md` is the agreement between all three |
| `resort-forecast-system` | This one. A job that trains, tests and publishes the model |

Every day at 02:00 UTC (05:00 in Addis Ababa) GitHub Actions runs `scripts/train.py`. The job:

1. reads rooms sold and events with its own limited database login,
2. checks the data and stops on serious problems,
3. tests the model on past weeks against two simple methods,
4. stops if the model is not better, and publishes nothing,
5. uploads the model to a private Hugging Face repository and adds a row to `model_versions`,
6. asks the API to check and use it.

More: [docs/MODEL.md](docs/MODEL.md) (how it works, rollback, results) and [docs/HOLIDAYS.md](docs/HOLIDAYS.md).

## Try it on your computer

You need Python 3.11. This uses invented data and publishes nothing:

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install --require-hashes -r requirements.txt -r requirements-dev.txt
python scripts/try_invented_data.py
pytest -q
```

With the local stack from `prediction-api/dev`, use `python scripts/train.py` and the settings below.
Add `PUBLISH_TARGET=local:/full/path` to store a model in a folder. The API can read it when `APP_ENV=development`.

## Settings

| Name | Where in GitHub | Needed | Meaning |
|---|---|---|---|
| `SUPABASE_URL` | secret | always | Project address, without `/rest/v1` |
| `SUPABASE_ANON_KEY` | secret | always | Sent as the `apikey` header. It gives no access by itself |
| `TRAINER_TOKEN` | secret | always | The job's own database login, see below |
| `HF_TOKEN` | secret | to publish | Hugging Face token that can write to this one repository only |
| `RELOAD_TOKEN` | secret | to publish | The same value as `RELOAD_TOKEN` in the API, at least 24 characters |
| `HF_REPO_ID` | variable | to publish | For example `owner/name`. The repository must exist and be **private** |
| `API_URL` | variable | to publish | Address of the API, without a `/` at the end |
| `MAX_ROOMS` | variable | no | Number of rooms. Higher values in the data stop the job. Set it |
| `PUBLISH_TARGET` | set by the workflow | no | `dry-run` (default), `huggingface`, or `local:/full/path` |
| `HORIZON_DAYS` | not used in GitHub | no | Length of each test, 7 to 90 days. Default 28, or 14 with less than a year of data |
| `DATA_IS_INVENTED` | not used in GitHub | no | `true` marks the numbers as invented. Such a model is never sent to Hugging Face |
| `ALLOW_PUBLIC_MODEL_REPO` | not used in GitHub | no | `true` allows a public repository. The model file holds the full room history, so do not do this |

No longer used: `HF_MODEL_FILE` and all `SUPABASE_..._TABLE` and `SUPABASE_..._COLUMN` variables.

### The trainer token

The token says "I am the role `trainer`". In the database this role can read `daily_occupancy (date, rooms_sold)` and
`events (date, event_name, event_type, expected_impact)`, and can add a model with status `candidate`. It cannot read staff,
prices or accounts, and it cannot make a model current. The role is made by migration `0003` in `prediction-api`.

```bash
# Put SUPABASE_JWT_SECRET in the environment first. Do not type it on the command line.
python scripts/make_trainer_token.py --days 90 | gh secret set TRAINER_TOKEN
```

- The token stops working after the chosen number of days (90 by default, 365 at most). The job then stops with a clear message
  and the old model stays in use. Put a reminder in your calendar.
- One token cannot be cancelled alone. If it leaks, change the JWT secret in Supabase, or run `revoke trainer from authenticator;`
  in the database and make a new role.
- **Newer Supabase projects** sign logins with asymmetric keys. This script only works while the project still accepts the legacy
  JWT secret. Check this in the Supabase dashboard under JWT keys. If the legacy secret is revoked, import your own signing key in
  Supabase and sign the same claims (`role`, `iat`, `exp`) with it. This script does not do that yet.

## Run it by hand

GitHub, Actions, Daily Model Training, Run workflow. "Only test" is on by default. Turn it off to publish.
It publishes only from the main branch.

## Change something

- Packages: edit `requirements.in`, then run `uv pip compile requirements.in --universal --python-version 3.11 --generate-hashes -o requirements.txt`.
  Do the same for `requirements-dev.in`. Keep prophet, pandas, numpy and cmdstanpy the same as in `prediction-api`.
- Holidays: see [docs/HOLIDAYS.md](docs/HOLIDAYS.md). Copy the new file to `prediction-api/data/` too.
- Before a commit: `ruff check . && ruff format --check . && mypy && pytest -q`
