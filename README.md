# grid-anomaly-watch

I built this to see if a simple model could spot odd changes in GB electricity demand without treating every Sunday as a problem. It checks demand every half hour, flags readings that look unusual for the time of year and day, and gives a short reason for each flag.

The data comes from Elexon's public BMRS endpoint (dataset ATL). The pipeline saves it locally in DuckDB, then a small Streamlit page shows the results. Nothing here confirms that an event happened on the grid; it's just a way to find readings worth looking at.

[Open the live dashboard](https://grid-anomaly-hnt3ukyzd6vnbu4m7pen6k.streamlit.app/)

It's the third repo next to `github-pulse` and `forecast-revisions`. Those two are about event feeds and forecast versions; this one is about the modelling question: what does "normal" mean, and how do you stop the detector from crying wolf every weekend.

## What it does

- `pipeline/ingest.py` pulls Elexon in 7-day chunks and keeps every raw JSON response in `data/raw/atl/`. Already-cached chunks are skipped, so a dead run resumes.
- `pipeline/transform.py` dedupes on `startTime` (latest `publishTime` wins) and builds a complete half-hour grid. Missing periods stay as rows with a NULL, so gaps are visible instead of absent. Bank holidays come from the `holidays` package (GB, England).
- `pipeline/model.py` fits the baseline below, scores every half-hour, and writes a human reason for each flag.
- `pipeline/evaluate.py` scores a held-out period (everything after 2025-10-31) and compares four rules, so the false-positive argument has numbers.
- `pipeline/checks.py` runs the data quality checks and stores them in a `dq_checks` table.
- `dashboard/app.py` is one Streamlit page: demand vs baseline, flags as red dots, the reasons, and the Sunday comparison.

## Run it

```bat
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m pipeline.run all
.venv\Scripts\python -m pytest -q
.venv\Scripts\streamlit run dashboard/app.py
```

`pipeline.run` also takes a single step (`ingest`, `transform`, `score`, `evaluate`, `checks`). The first ingest makes 165 requests and takes a couple of minutes; after that it's local. Raw downloads are gitignored; `reports/` is not - the CSVs in there are from the last run.

To deploy or manage the app, go to [Streamlit Community Cloud](https://share.streamlit.io/) and deploy `dashboard/app.py` from `main`. The app needs `data/demand.duckdb`, so that snapshot is checked in; the raw JSON downloads stay out of Git. If you rerun the pipeline and want the hosted app to show the new data, push the refreshed database too.

## What's in the data

- 2023-11-01 → 2026-12-29 (the API's archive starts late Oct 2023, so I start at the first full month).
- 50,707 half-hours with a reading, 4,737 missing (8.5%). The feed has holes, sometimes 20 hours long - that's real, not a bug in the fetch.
- 273 readings below 13 GW or above 60 GW got nulled in transform. GB demand has never been under ~13.5 GW; those values come in little clusters inside missing blocks, so they look like partial metering, not the grid.
- A further 15 readings were 10+ sigma from the baseline (same shape of hole, just closer to 13 GW). The model marks them `is_glitch` and doesn't call them events.

## How I set the baseline

Working in logs, all with medians:

```
log(demand) = seasonal(day of year)
            + weekday level
            + half-hour of day
            + weekday x half-hour
            + bank-holiday adjustment
            + trailing 14-day level
```

`z` is the residual divided by `1.4826 * median(|residual|)` for that half-hour and season (winter = Nov-Mar). Flag when `|z| > 3.5`.

The parts earn their keep:

- **seasonal** - a winter morning is not a summer morning. Pooled across years by day of year, smoothed.
- **weekday x half-hour** - Sunday morning is its own shape, not "Wednesday minus a bit".
- **holiday adjustment** - the average bank holiday sits below a normal same-weekday day. Christmas is still lower than the average holiday, so it can still flag: "Drop -26% vs holiday baseline (Christmas Day)".
- **trailing 14-day level** - summer 2026 ran several GW under summer 2025 (Jul mean 28.4 vs 31.1 GW). Without it, the whole summer got flagged as one long dip.

The sigma is per half-hour and season because winter variance is not summer variance.

## Does it just flag every Sunday?

That was the question to answer, so `evaluate.py` runs the same data through four rules. Rates are the share of half-hours flagged inside each group; the eval window is 2025-11-01 → 2026-12-29.

| rule | flagged | all half-hours | Sunday | weekday | weekend share of flags |
|---|---:|---:|---:|---:|---:|
| plain threshold (train 2.5-97.5 percentile) | 600 | 3.8% | 5.1% | 3.8% | 28% |
| global z-score, \|z\| > 3 | 0 | 0.0% | 0.0% | 0.0% | - |
| season + time of day, **no weekday** (2σ) | 1113 | 7.0% | **16.2%** | 3.1% | 64% |
| full model (2σ) | 1087 | 6.9% | 8.6% | 5.4% | 37% |
| season + time of day, **no weekday** (3.5σ) | 106 | 0.7% | **2.2%** | 0.2% | **81%** |
| full model (3.5σ, production) | 124 | 0.8% | 1.4% | 0.4% | 48% |

What I take from it:

- The plain absolute threshold flags 3.8% of all half-hours and almost none of them are interesting - it's just winter peaks and summer nights.
- The global z-score is the opposite failure: 3 sigma on a series with a 12 GW seasonal swing fires zero times in fourteen months.
- The weekday-blind baseline is the "flags every weekend" one. At the production threshold 81% of its flags land on Sat/Sun, and on Sundays it fires ~12x more often than on weekdays. A bit of weekday structure in the baseline mostly fixes that.
- The full model still flags Sundays a little more than weekdays (1.4% vs 0.4%). Some of those are real: Easter Sunday is not a UK bank holiday but behaves like one, and a few summer Sundays were genuinely far below a normal Sunday. I'd rather keep those than flatten the whole weekday effect.

Same numbers in `reports/backtest_summary.csv`.

## A few things it flagged

124 half-hours in 49 episodes over the eval window (0.61% of what it scored). Worst few (`reports/episodes.csv`):

| when | peak | why |
|---|---|---|
| 2026-06-25 14:00-19:00 | +43% / +46% | `Spike +43% vs Thu baseline at Thu 14:00` |
| 2026-04-12 07:30-12:00 | -24% | `Drop -24% vs Sun baseline at Sun 09:00; -22% vs same slot last week` |
| 2026-05-24 09:00-11:30 | -23% | `Drop -23% vs Sun baseline at Sun 09:00; -27% vs same slot last week` |
| 2026-12-25 09:00-10:00 | -26% | `Drop -26% vs holiday baseline (Christmas Day) ... -31% vs same slot last week` |
| 2026-05-25 09:00-09:30 | -21% | `Drop -21% vs holiday baseline (Spring Bank Holiday)` |

Every flag carries the baseline it was compared to and, when it's at least 5% away, the same half-hour last week. `reports/eval_anomalies.csv` has all 124 rows.

## Things I had to figure out

- The BMRS endpoint I first copied (`/demand/total/actual`) now 301s to `/demand/actual/total`, and curl doesn't follow redirects by default. The new one also caps `from`–`to` at 7 inclusive days, which is why ingest walks weeks.
- Missing data here isn't random. Long holes, and inside the holes a handful of low readings that look like only part of the meters reported. If they're left in, they dominate the anomaly list (a -80% "drop") and the model looks broken. Hence the 13 GW floor plus the 10-sigma glitch rule.
- `settlementDate` + `settlementPeriod` are the UK's local half-hours, so DST days have 46 or 50 of them, not 48. Using them directly (instead of UTC timestamps) means no DST logic in the model; the grid just has extra rows on those two days a year.
- Year-over-year drift: demand is not stationary. The pooled seasonal curve alone flagged all of summer 2026; the trailing 14-day level fixed it without looking ahead (today excluded from the median).
- There are no labels. I can't compute precision or recall on real events. The backtest is about behaviour - where and how often each rule fires - plus a manual look at the top episodes.

## Things I might try next

- Weather-adjusted baseline (temperature, wind) - a cold snap is half the story behind a winter spike, and right now the model doesn't know it.
- A small labelled list of known events (industrial shutdowns, DSR trials) to turn the backtest into recall.
- Alerting: run the score step on a schedule and only notify for new episodes.
- Try STL or a GAM as a drop-in baseline and compare flag counts on the same eval window.
- TODOs in code: the holiday adjustment is a single per-slot effect, not per-holiday; the trailing level is fixed at 14 days.

## Layout

```
pipeline/
  config.py      paths, API url, train split, thresholds
  ingest.py      fetch weekly chunks -> data/raw/atl
  transform.py   dedupe, complete grid, holidays, plausibility
  model.py       Baseline, reasons, episodes
  evaluate.py    four-rule comparison + episode table
  checks.py      data quality
  run.py         python -m pipeline.run all
dashboard/app.py
tests/
reports/         backtest_summary.csv, episodes.csv, eval_anomalies.csv
```
