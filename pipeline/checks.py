import datetime as dt

import pandas as pd

from . import config, db

REQUIRED = {"settlement_date", "settlement_period", "start_time", "demand_mw", "publish_time", "dow", "is_holiday"}


def _max_run(mask: pd.Series) -> int:
    best = cur = 0
    for m in mask.to_numpy():
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def run_checks() -> pd.DataFrame:
    con = db.connect()
    cols = {r[0] for r in con.execute("DESCRIBE demand").fetchall()}
    n = con.execute("SELECT count(*) FROM demand").fetchone()[0]
    n_dupes = con.execute(
        "SELECT count(*) - count(DISTINCT (settlement_date, settlement_period)) FROM demand"
    ).fetchone()[0]
    lo, hi = con.execute("SELECT min(demand_mw), max(demand_mw) FROM demand WHERE demand_mw IS NOT NULL").fetchone()
    out_of_range = con.execute("SELECT count(*) FROM demand_raw WHERE demand_mw < 13000 OR demand_mw > 60000").fetchone()[0]
    last_ts, last_pub = con.execute("SELECT max(start_time), max(publish_time) FROM demand").fetchone()
    last_date = con.execute("SELECT max(settlement_date) FROM demand").fetchone()[0]
    con.close()

    demand = db.query("SELECT settlement_date, settlement_period, demand_mw, start_time, is_missing FROM demand ORDER BY settlement_date, settlement_period")
    demand["settlement_date"] = pd.to_datetime(demand["settlement_date"]).dt.date
    per_day = demand.groupby("settlement_date")["settlement_period"].count()

    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    missing = int(demand["is_missing"].sum())
    implausible = db.query("SELECT count(*) AS n FROM demand WHERE was_implausible").iloc[0, 0]
    glitches = db.query(
        "SELECT count(*) AS n FROM demand_scored WHERE is_glitch"
    ).iloc[0, 0] if "demand_scored" in {r[0] for r in db.query("SHOW TABLES").itertuples(index=False)} else 0
    results = []

    def add(check, ok, detail, status=None):
        results.append({"check": check, "status": status or ("pass" if ok else "warn"), "detail": detail})

    add("required columns present", REQUIRED <= cols, f"missing: {sorted(REQUIRED - cols) or 'none'}")
    add("rows loaded", n > 0, f"{n} half-hours")
    add("no duplicate settlement keys", n_dupes == 0, f"{n_dupes} duplicates")
    add("demand in plausible range (13-60 GW)", out_of_range == 0, f"{out_of_range} raw rows outside; cleaned series {lo:,.0f}-{hi:,.0f} MW")
    add("implausible readings nulled, not scored", True, f"{implausible} rows outside 13-60 GW set to missing in transform", status="pass" if implausible < n * 0.01 else "warn")
    add("feed glitches (|z| > 10) ignored as events", True, f"{glitches} readings look like partial metering, not demand", status="pass" if glitches < n * 0.005 else "warn")
    add("accounting days have 46/48/50 periods", bool(per_day.isin([46, 48, 50]).all()),
        f"{int((~per_day.isin([46, 48, 50])).sum())} days with odd counts")
    add("no timestamps in the future", last_ts <= now, f"latest start_time {last_ts} (UTC)")
    age_h = (now - last_ts).total_seconds() / 3600 if last_ts is not None else 1e9
    add("fresh: latest half-hour < 36h old", age_h < 36, f"{age_h:.1f}h old")
    add("missing half-hours", missing == 0, f"{missing} missing ({missing / n:.2%}), longest gap {_max_run(demand['is_missing'])} half-hours")
    add("publish lag sane (< 24h)", (last_pub - last_ts).total_seconds() < 86400, f"latest publish is {(last_pub - last_ts).total_seconds() / 3600:.1f}h after last start_time")

    df = pd.DataFrame(results)
    con = db.connect()
    con.execute("CREATE OR REPLACE TABLE dq_checks AS SELECT * FROM df")
    con.close()

    print("\ndata quality")
    print(df.to_string(index=False))
    return df
