# The forecast model

## What it uses

- Rooms sold per day (`daily_occupancy`), only finished days.
- Events, grouped by type ("wedding", "conference"), not by name. A model can only learn from things that happen again. Event names
  are not stored in the model. A medium impact also covers one day before and after, a high impact two days.
- The holiday file, see [HOLIDAYS.md](HOLIDAYS.md).

It does **not** use `actual_vs_predicted`. Anyone could write to that table, so it is not trusted.

The model is Prophet with a trend, a week pattern, holidays and events. A year pattern is only used when even the first test has two
years of data before it. The range is an 80% range: about 8 of 10 days should fall inside.

## Data checks

| Stops the job | Only a warning |
|---|---|
| Below zero, not a number, above `MAX_ROOMS`, a future day | The same day twice with the same number |
| The same day with two different numbers | Days without a number (they are unknown, not zero) |
| More than 20% of the days missing | Some days missing |
| Fewer than 112 usable days | Newest day more than 7 days old |
| Newest day more than 60 days old | Events with an unclear date or impact |

## Tests before publishing

The job goes back in time four times. Each time it trains only on earlier days, forecasts the next 28 days (14 with less than a year
of data) and compares with what happened. The same days are also forecast by two simple methods:

- **Same weekday last week**: the newest known value for that weekday.
- **Same period last year**: the value 364 days before. Only used when it exists for every test day.

A model is published only if:

1. its WAPE (total error divided by total rooms) is smaller than the best simple method, and
2. 60% to 95% of the real numbers fall inside its 80% range.

Otherwise the job ends with exit code 2 and the old model stays in use. Exit code 1 means another problem.
All numbers are saved in `metrics` in `model_versions`. WAPE and coverage are shares: `0.10` means 10%.

Limits of these tests: they assume events were already known on the day of the forecast, because the table does not say when an event
was added. This can make events look a little too useful. All settings are the same for every resort; nothing is tuned to the test days.

## What is published

`versions/<version>/model.json` (Prophet's own JSON, not pickle, so reading it cannot run code) and `metadata.json` (dates, rows,
metrics, SHA-256, package versions, SHA-256 of the holiday file). The database row keeps the exact Hugging Face commit and the SHA-256.
The API downloads that commit, compares the SHA-256, makes a test forecast and only then uses the model.

The model file holds the full history of rooms sold. The job refuses to upload to a public repository.

## Go back to an older model

1. The owner opens Settings, Forecast model, and chooses "Go back". Or call `POST /model/rollback`, or `POST /model/activate`
   with a version. The API checks the file again first.
2. The next daily run can publish a new model. To stay on the old one, turn the workflow off in GitHub, Actions.

Do not delete old commits in Hugging Face. Rollback needs them.

## Results

**There are no results on real data yet.** The real data was not read. The numbers below come from invented data made by
`training/invented.py`. They show that the job works. They say nothing about how good the forecast is for a real resort.

`python scripts/try_invented_data.py --days <days> --seed <seed>` on 26 December 2026:

| Days | Seed | Model WAPE | Last week | Last year | In range | Events change the error by | Result |
|---|---|---|---|---|---|---|---|
| 120 | 7 | 9.8% | 14.3% | - | 59% | -2.3 points | refused (range) |
| 120 | 8 | 10.1% | 13.7% | - | 66% | +0.4 | passed |
| 120 | 9 | 11.1% | 16.4% | - | 55% | -1.2 | refused (range) |
| 200 | 7 | 9.1% | 14.7% | - | 64% | -2.5 | passed |
| 200 | 8 | 9.8% | 9.9% | - | 70% | +0.2 | passed |
| 200 | 9 | 11.1% | 16.1% | - | 70% | no events in the test | passed |
| 400 | 7 | 12.1% | 14.5% | - | 63% | -1.1 | passed |
| 400 | 8 | 13.8% | 15.9% | - | 59% | +0.5 | refused (range) |
| 400 | 9 | 13.0% | 11.9% | - | 52% | -0.3 | refused (error and range) |
| 1100 | 7 | 10.1% | 15.9% | 14.8% | 71% | -1.1 | passed |
| 1100 | 8 | 8.9% | 13.8% | 14.9% | 79% | -0.9 | passed |
| 1100 | 9 | 9.6% | 17.0% | 14.1% | 72% | -1.1 | passed |

What this shows: with less than about two and a half years of data the range is often too narrow, and a refusal is normal.
In this invented data events help when there are enough of them. Real events may behave differently, and the job reports it on every run.
