import json

import holidays as hol
import numpy as np
import pandas as pd

from . import config, db

REQUIRED_KEYS = {"startTime", "settlementDate", "settlementPeriod", "quantity", "publishTime"}

DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def read_raw() -> pd.DataFrame:
    frames = []
    for path in sorted(config.RAW_DIR.glob("*.json")):
        payload = json.loads(path.read_text())
        rows = payload.get("data", [])
        if not rows:
            continue
        missing = REQUIRED_KEYS - set(rows[0])
        if missing:
            raise ValueError(f"{path.name}: unexpected schema, missing {sorted(missing)}")
        frames.append(pd.DataFrame(rows))

    if not frames:
        raise RuntimeError("no raw chunks in data/raw/atl - run ingest first")

    df = pd.concat(frames, ignore_index=True)
    df = df.rename(
        columns={
            "startTime": "start_time",
            "settlementDate": "settlement_date",
            "settlementPeriod": "settlement_period",
            "quantity": "demand_mw",
            "publishTime": "publish_time",
        }
    )
    for col in ("start_time", "publish_time"):
        df[col] = pd.to_datetime(df[col], utc=True).dt.tz_localize(None)
    df["settlement_date"] = pd.to_datetime(df["settlement_date"]).dt.date
    df["settlement_period"] = df["settlement_period"].astype(int)
    df["demand_mw"] = pd.to_numeric(df["demand_mw"], errors="coerce")

    # the same settlement period shows up at the edge of two chunks and can be
    # revised; latest publish wins
    df = df.sort_values("publish_time").drop_duplicates("start_time", keep="last")
    return df.reset_index(drop=True)


def holiday_lookup(start, end):
    years = range(start.year, end.year + 1)
    cal = hol.country_holidays("GB", subdiv="ENG", years=years)
    return {pd.Timestamp(d).date(): name for d, name in cal.items()}


def build_grid(actual: pd.DataFrame, start, end) -> pd.DataFrame:
    dates = pd.date_range(start, end, freq="D").date
    grid = pd.MultiIndex.from_product([dates, range(1, 49)], names=["settlement_date", "settlement_period"]).to_frame(index=False)

    # DST days have 46 or 50 settlement periods, not 48
    extra = actual.loc[actual["settlement_period"] > 48, ["settlement_date", "settlement_period"]].drop_duplicates()
    if len(extra):
        grid = pd.concat([grid, extra], ignore_index=True)

    out = grid.merge(
        actual[["settlement_date", "settlement_period", "start_time", "demand_mw", "publish_time"]],
        on=["settlement_date", "settlement_period"],
        how="left",
    )
    out["start_time"] = pd.to_datetime(out["start_time"])
    out["publish_time"] = pd.to_datetime(out["publish_time"])

    # whole-country demand has never been under ~13.5 GW, and the low readings
    # cluster in the middle of missing blocks - they're partial-metering
    # artefacts, not the grid. Null them and let the DQ check count them.
    bad = out["demand_mw"].notna() & ((out["demand_mw"] < 13000) | (out["demand_mw"] > 60000))
    out["was_implausible"] = bad
    out.loc[bad, "demand_mw"] = np.nan

    cal = holiday_lookup(start, end)
    out["dow"] = pd.to_datetime(out["settlement_date"]).dt.day_of_week
    out["is_weekend"] = out["dow"] >= 5
    out["holiday_name"] = out["settlement_date"].map(cal)
    out["is_holiday"] = out["holiday_name"].notna()
    out["is_missing"] = out["demand_mw"].isna()
    return out.sort_values(["settlement_date", "settlement_period"]).reset_index(drop=True)


def transform() -> dict:
    actual = read_raw()
    start = config.START
    end = max(d for d in actual["settlement_date"] if d <= config.end_date())
    grid = build_grid(actual, start, end)

    con = db.connect()
    con.execute("CREATE OR REPLACE TABLE demand_raw AS SELECT * FROM actual")
    con.execute("CREATE OR REPLACE TABLE demand AS SELECT * FROM grid")
    n_actual = con.execute("SELECT count(*) FROM demand WHERE demand_mw IS NOT NULL").fetchone()[0]
    n_missing = con.execute("SELECT count(*) FROM demand WHERE demand_mw IS NULL").fetchone()[0]
    n_dupes = con.execute(
        "SELECT count(*) - count(DISTINCT (settlement_date, settlement_period)) FROM demand"
    ).fetchone()[0]
    n_bad = con.execute("SELECT count(*) FROM demand WHERE was_implausible").fetchone()[0]
    con.close()

    print(
        f"transform: {start} .. {end}, {n_actual} half-hours with data, "
        f"{n_missing} missing ({n_bad} implausible readings nulled), {n_dupes} duplicate keys"
    )
    return {"start": start, "end": end, "actual": n_actual, "missing": n_missing, "dupes": n_dupes, "implausible": n_bad}
