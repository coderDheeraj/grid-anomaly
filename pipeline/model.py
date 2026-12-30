"""What does a normal half-hour look like?

    log(demand) ~ seasonal(day of year)
                + weekday level
                + half-hour shape
                + weekday x half-hour
                + holiday adjustment

Fitted with medians in log space so a handful of wild days don't drag the
baseline. z is the distance from that baseline in robust sigmas
(1.4826 * median absolute residual), per half-hour and season.
"""

import numpy as np
import pandas as pd

from . import config, db

DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
SHRINK = 8.0         # sparse (dow, slot) cells get pulled back towards the plain slot shape
HOL_SHRINK = 10.0
SIGMA_FLOOR = 0.015  # log units, stops flat summer nights getting absurd z-scores


def _season(month):
    return np.where(np.isin(month, [11, 12, 1, 2, 3]), "winter", "summer")


class Baseline:
    def __init__(self, threshold: float = config.THRESHOLD, weekday_aware: bool = True):
        self.threshold = threshold
        self.weekday_aware = weekday_aware
        self.dow = pd.Series(0.0, index=range(7))
        self.inter = pd.Series(dtype=float)

    def fit(self, df: pd.DataFrame):
        d = df.loc[df["demand_mw"].notna()].copy()
        d["y"] = np.log(d["demand_mw"])
        d["doy"] = pd.to_datetime(d["settlement_date"]).dt.day_of_year
        d["month"] = pd.to_datetime(d["settlement_date"]).dt.month

        # seasonal level from daily means, so the 48 slots don't drown out the date
        daily = d.groupby("settlement_date")["y"].mean()
        curve = pd.Series(daily.values, index=pd.to_datetime(daily.index).day_of_year).groupby(level=0).median()
        curve = curve.reindex(range(1, 367)).interpolate().bfill().ffill()
        pad = 7
        wrapped = pd.concat([curve.iloc[-pad:], curve, curve.iloc[:pad]])
        curve = wrapped.rolling(2 * pad + 1, center=True, min_periods=1).mean().iloc[pad:-pad]
        self.seasonal = curve.to_numpy()

        v = d["y"] - self.seasonal[d["doy"].to_numpy() - 1]
        self.level = float(v.median())
        v = v - self.level

        if self.weekday_aware:
            self.dow = v.groupby(d["dow"]).median()
            v = v - d["dow"].map(self.dow)

        self.slot = v.groupby(d["settlement_period"]).median()
        v = v - d["settlement_period"].map(self.slot)

        if self.weekday_aware:
            # weekday x slot keeps the shape the same on public holidays, which look
            # like Sundays but not exactly
            cells = v.groupby([d["dow"], d["settlement_period"]]).agg(["median", "count"])
            self.inter = (cells["median"] * cells["count"] / (cells["count"] + SHRINK)).rename("inter")
            resid = v - pd.MultiIndex.from_arrays([d["dow"], d["settlement_period"]]).map(self.inter).to_numpy()
        else:
            resid = v.to_numpy()

        d = d.assign(resid=np.asarray(resid), season=_season(d["month"]))

        # demand drifts year to year (summer 2026 ran ~2 GW under summer 2025).
        # a pooled day-of-year curve can't see that, so carry a trailing level:
        # median residual over the previous 14 days, today excluded.
        trailing = self._trailing(d["settlement_date"], d["resid"])
        d["trailing"] = trailing.to_numpy()
        d["adj_resid"] = d["resid"] - d["trailing"]

        mad = d.groupby(["settlement_period", "season"])["adj_resid"].apply(lambda s: 1.4826 * s.abs().median())
        self.sigma = mad.clip(lower=SIGMA_FLOOR)
        self.sigma_fallback = d.groupby("settlement_period")["adj_resid"].apply(lambda s: 1.4826 * s.abs().median()).clip(lower=SIGMA_FLOOR)

        # how far the average bank holiday sits from a normal same-weekday day
        h = d.loc[d["is_holiday"]]
        if len(h) >= 200:
            g = h.groupby("settlement_period")["adj_resid"].agg(["median", "count"])
            self.holiday = (g["median"] * g["count"] / (g["count"] + HOL_SHRINK)).reindex(range(1, 51)).fillna(0.0)
        else:
            self.holiday = pd.Series(0.0, index=range(1, 51))
        return self

    @staticmethod
    def _trailing(dates, resid) -> pd.Series:
        daily = pd.Series(np.asarray(resid), index=pd.to_datetime(pd.Series(dates))).groupby(level=0).median()
        trail = daily.shift(1).rolling(14, min_periods=5).median()
        return pd.to_datetime(pd.Series(dates)).map(trail).fillna(0.0)

    def predict_log(self, df: pd.DataFrame) -> np.ndarray:
        doy = pd.to_datetime(df["settlement_date"]).dt.day_of_year.to_numpy()
        dow = df["dow"].to_numpy()
        slot = df["settlement_period"].to_numpy()
        month = pd.to_datetime(df["settlement_date"]).dt.month.to_numpy()

        out = self.seasonal[doy - 1] + self.level
        out = out + self.dow.reindex(dow).to_numpy()
        out = out + self.slot.reindex(slot).to_numpy()
        out = out + self.inter.reindex(pd.MultiIndex.from_arrays([dow, slot])).fillna(0.0).to_numpy()

        hol = df["is_holiday"].to_numpy()
        if hol.any():
            out[hol] += self.holiday.reindex(slot[hol]).to_numpy()

        return out

    def sigma_for(self, df: pd.DataFrame) -> np.ndarray:
        slot = df["settlement_period"].to_numpy()
        month = pd.to_datetime(df["settlement_date"]).dt.month.to_numpy()
        season = _season(month)
        keys = list(zip(slot, season))
        s = self.sigma.reindex(keys).to_numpy()
        missing = np.isnan(s)
        if missing.any():
            s[missing] = self.sigma_fallback.reindex(slot[missing]).to_numpy()
        return s

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.sort_values(["settlement_date", "settlement_period"]).reset_index(drop=True).copy()
        static = self.predict_log(out)
        logd = np.log(out["demand_mw"].to_numpy())
        resid = pd.Series(logd - static)
        out["trailing_level"] = self._trailing(out["settlement_date"], resid).to_numpy()
        logged = static + out["trailing_level"].to_numpy()
        out["expected_mw"] = np.exp(logged)
        out["z"] = (logd - logged) / self.sigma_for(out)
        absz = out["z"].abs()
        out["is_glitch"] = absz.gt(config.GLITCH_Z).fillna(False)
        out["is_anomaly"] = absz.gt(self.threshold).fillna(False) & ~out["is_glitch"]
        out["pct_vs_expected"] = out["demand_mw"] / out["expected_mw"] - 1
        return out


def slot_time(period: int) -> str:
    p = int(period) - 1
    return f"{p // 2:02d}:{30 * (p % 2):02d}"


def build_reason(row) -> str:
    direction = "Spike" if row["z"] > 0 else "Drop"
    when = f"{DOW[int(row['dow'])]} {slot_time(row['settlement_period'])}"
    if bool(row.get("is_holiday", False)) and row.get("holiday_name"):
        base = f"holiday baseline ({row['holiday_name']})"
    else:
        base = f"{DOW[int(row['dow'])]} baseline"

    text = f"{direction} {row['pct_vs_expected']:+.0%} vs {base} at {when}"
    lw = row.get("last_week_mw")
    if pd.notna(lw) and lw > 0:
        change = row["demand_mw"] / lw - 1
        if abs(change) >= 0.05:
            text += f"; {change:+.0%} vs same slot last week"
    return text


def add_episodes(scored: pd.DataFrame) -> pd.DataFrame:
    out = scored.sort_values(["settlement_date", "settlement_period"]).reset_index(drop=True)
    grid_pos = pd.to_datetime(out["settlement_date"]).map(pd.Timestamp.toordinal) * 100 + out["settlement_period"]
    new_ep = out["is_anomaly"] & (~out["is_anomaly"].shift(1, fill_value=False) | (grid_pos.diff() > 1))
    out["episode_id"] = new_ep.cumsum().where(out["is_anomaly"])
    return out


def score_all() -> pd.DataFrame:
    demand = db.query("SELECT * FROM demand ORDER BY settlement_date, settlement_period")
    demand["settlement_date"] = pd.to_datetime(demand["settlement_date"]).dt.date

    train_mask = demand["settlement_date"] <= config.TRAIN_END
    model = Baseline().fit(demand.loc[train_mask])

    scored = model.score(demand)
    scored["split"] = np.where(train_mask, "train", "eval")

    last_week = demand[["settlement_date", "settlement_period", "demand_mw"]].copy()
    last_week["settlement_date"] = pd.to_datetime(last_week["settlement_date"]).dt.date + pd.Timedelta(days=7)
    last_week = last_week.rename(columns={"demand_mw": "last_week_mw"})
    scored = scored.merge(last_week, on=["settlement_date", "settlement_period"], how="left")

    scored["reason"] = ""
    flagged = scored["is_anomaly"]
    scored.loc[flagged, "reason"] = scored.loc[flagged].apply(build_reason, axis=1)

    scored = add_episodes(scored)

    con = db.connect()
    con.execute("CREATE OR REPLACE TABLE demand_scored AS SELECT * FROM scored")
    con.close()

    ev = scored.loc[scored["split"] == "eval"]
    print(
        f"score: train n={int(train_mask.sum())}, eval n={len(ev)}; "
        f"flags in eval: {int(ev['is_anomaly'].sum())} half-hours "
        f"({ev['is_anomaly'].mean():.2%}), {ev['episode_id'].dropna().nunique()} episodes; "
        f"{int(ev['is_glitch'].sum())} readings too far out to be grid behaviour (ignored)"
    )
    return scored
