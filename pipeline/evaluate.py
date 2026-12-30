"""Is the model actually better, or just quieter?

No ground-truth labels in a demand feed, so the honest comparison is:
how often does each rule fire, and where. A rule that fires every Sunday is
useless even if you can't prove it's wrong.
"""

import numpy as np
import pandas as pd

from . import config, db
from .model import Baseline, DOW


def _row(name, frame, flag):
    f = frame.assign(flag=pd.Series(flag).fillna(False).to_numpy()).loc[frame["demand_mw"].notna()]
    flagged = f["flag"]

    def rate(mask):
        n = int(mask.sum())
        return float(flagged[mask].mean()) if n else np.nan

    return {
        "method": name,
        "flagged_half_hours": int(flagged.sum()),
        "pct_flagged": float(flagged.mean()),
        "sunday_flag_rate": rate(f["dow"] == 6),
        "saturday_flag_rate": rate(f["dow"] == 5),
        "weekday_flag_rate": rate((f["dow"] < 5) & (~f["is_holiday"])),
        "holiday_flag_rate": rate(f["is_holiday"]),
        "weekend_share_of_flags": float(f.loc[flagged, "dow"].ge(5).mean()) if flagged.any() else np.nan,
    }


def compare(ev: pd.DataFrame, train: pd.DataFrame, scored_ev: pd.DataFrame) -> pd.DataFrame:
    rows = []

    lo, hi = train["demand_mw"].quantile([0.025, 0.975])
    rows.append(_row("plain absolute threshold (train 2.5-97.5%)", ev, (ev["demand_mw"] < lo) | (ev["demand_mw"] > hi)))

    mu, sd = train["demand_mw"].mean(), train["demand_mw"].std()
    rows.append(_row("global z-score (|z| > 3)", ev, ((ev["demand_mw"] - mu) / sd).abs() > 3))

    # same model with the weekday term switched off: the "why is it always Sunday" version.
    # shown at the production threshold and at a looser 2 sigma, because the
    # weekend bias is much easier to see when the rule is allowed to fire more.
    blind_model = Baseline(weekday_aware=False).fit(train)
    blind = blind_model.score(ev)
    full = ev.merge(
        scored_ev[["settlement_date", "settlement_period", "z", "is_glitch"]],
        on=["settlement_date", "settlement_period"],
        how="left",
    )
    for thr in (2.0, config.THRESHOLD):
        tag = f"{thr:g} sigma"
        rows.append(_row(f"season + time of day, no weekday ({tag})", ev, blind["z"].abs() > thr))
        rows.append(_row(f"full model ({tag})", ev, (full["z"].abs() > thr) & ~full["is_glitch"]))

    return pd.DataFrame(rows)


def episodes_table(scored: pd.DataFrame) -> pd.DataFrame:
    flagged = scored.loc[scored["is_anomaly"] & (scored["split"] == "eval")].copy()
    if flagged.empty:
        return pd.DataFrame()

    rows_ = []
    for ep_id, g in flagged.groupby("episode_id"):
        g = g.sort_values(["settlement_date", "settlement_period"])
        peak = g.loc[g["z"].abs().idxmax()]
        rows_.append(
            {
                "episode_id": int(ep_id),
                "start": f"{g['settlement_date'].iloc[0]} {int(g['settlement_period'].iloc[0]):02d}",
                "end": f"{g['settlement_date'].iloc[-1]} {int(g['settlement_period'].iloc[-1]):02d}",
                "half_hours": len(g),
                "peak_z": round(float(peak["z"]), 2),
                "peak_pct": round(float(peak["pct_vs_expected"]), 3),
                "reason": peak["reason"],
            }
        )
    return pd.DataFrame(rows_).sort_values("peak_z", key=lambda s: s.abs(), ascending=False)


def evaluate() -> pd.DataFrame:
    demand = db.query("SELECT * FROM demand ORDER BY settlement_date, settlement_period")
    scored = db.query("SELECT * FROM demand_scored ORDER BY settlement_date, settlement_period")
    for frame in (demand, scored):
        frame["settlement_date"] = pd.to_datetime(frame["settlement_date"]).dt.date

    train = demand.loc[demand["settlement_date"] <= config.TRAIN_END]
    ev = demand.loc[demand["settlement_date"] > config.TRAIN_END].reset_index(drop=True)
    scored_ev = scored.loc[scored["split"] == "eval"].reset_index(drop=True)

    table = compare(ev, train, scored_ev)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.REPORTS_DIR / "backtest_summary.csv", index=False)

    flagged = scored_ev.loc[scored_ev["is_anomaly"]].copy()
    flagged["settlement_date"] = pd.to_datetime(flagged["settlement_date"]).dt.date
    slim = flagged[
        ["settlement_date", "settlement_period", "dow", "demand_mw", "expected_mw", "z", "pct_vs_expected", "reason"]
    ].sort_values("z", key=lambda s: s.abs(), ascending=False)
    slim.to_csv(config.REPORTS_DIR / "eval_anomalies.csv", index=False)

    eps = episodes_table(scored)
    eps.to_csv(config.REPORTS_DIR / "episodes.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nbacktest on eval period (rates are share of half-hours flagged)")
    print(table.round(3).to_string(index=False))
    print(f"\n{len(eps)} episodes, top 10 by |z|:")
    print(eps.head(10).to_string(index=False))
    return table
