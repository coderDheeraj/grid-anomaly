import datetime as dt

import numpy as np
import pandas as pd
import pytest

from pipeline.model import Baseline, add_episodes, build_reason


def make_demand(days: int = 150, start=dt.date(2024, 1, 1), seed: int = 7) -> pd.DataFrame:
    """Fake but structured: yearly wave, weekday/weekend gap, two daily peaks."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(days):
        d = start + dt.timedelta(days=i)
        dow = d.weekday()
        annual = 1 + 0.12 * np.sin(2 * np.pi * i / 365)
        weekend = 0.92 if dow >= 5 else 1.0
        for p in range(1, 49):
            shape = 1 + 0.22 * np.sin(2 * np.pi * (p - 18) / 48) + 0.10 * np.sin(2 * np.pi * (p - 10) / 24)
            if dow >= 5:
                shape = 1 + 0.7 * (shape - 1)
            mw = 33000 * annual * weekend * shape * (1 + rng.normal(0, 0.03))
            rows.append({"settlement_date": d, "settlement_period": p, "dow": dow, "demand_mw": mw})
    df = pd.DataFrame(rows)
    df["is_holiday"] = False
    df["holiday_name"] = None
    return df


def test_normal_weekends_are_not_flagged():
    df = make_demand(150)
    model = Baseline().fit(df.iloc[: 110 * 48])
    scored = model.score(df)
    tail = scored.iloc[110 * 48 :]
    weekends = tail.loc[tail["dow"] >= 5]
    assert weekends["is_anomaly"].mean() < 0.05
    assert tail["is_anomaly"].mean() < 0.02


def test_spike_is_flagged_with_a_reason():
    df = make_demand(150)
    target = df.index[(df["dow"] == 2) & (df["settlement_period"] == 32)][-3:][0]
    df.loc[target, "demand_mw"] *= 1.15

    model = Baseline().fit(df.iloc[: 110 * 48])
    scored = add_episodes(model.score(df))
    row = scored.loc[target]

    assert bool(row["is_anomaly"])
    assert row["z"] > 3.5
    reason = build_reason(row)
    assert reason.startswith("Spike")
    assert "baseline" in reason


def test_absurd_drop_is_a_glitch_not_an_anomaly():
    df = make_demand(130)
    target = df.index[(df["dow"] == 1) & (df["settlement_period"] == 20)][-2:][0]
    df.loc[target, "demand_mw"] = 3000

    scored = Baseline().fit(df.iloc[: 100 * 48]).score(df)
    row = scored.loc[target]
    assert bool(row["is_glitch"])
    assert not bool(row["is_anomaly"])


def test_weekday_blind_baseline_over_flags_sundays():
    df = make_demand(240, seed=3)
    train, test = df.iloc[: 180 * 48], df.iloc[180 * 48 :].reset_index(drop=True)

    full = Baseline(weekday_aware=True).fit(train).score(test)
    blind = Baseline(weekday_aware=False).fit(train).score(test)

    sunday = test["dow"] == 6
    full_sunday = full.loc[sunday, "z"].abs().mean()
    blind_sunday = blind.loc[sunday, "z"].abs().mean()
    assert blind_sunday > full_sunday


def test_episodes_join_consecutive_flags_only():
    df = make_demand(3)
    scored = add_episodes(df.assign(is_anomaly=[True, True, False, True] + [False] * (len(df) - 4)))
    assert scored["episode_id"].dropna().nunique() == 2
    assert scored["is_anomaly"].sum() == 3


def test_missing_demand_scores_as_nan():
    df = make_demand(60)
    df.loc[df.index[-48], "demand_mw"] = np.nan
    scored = Baseline().fit(df.iloc[: 40 * 48]).score(df)
    row = scored.loc[df.index[-48]]
    assert np.isnan(row["z"])
    assert not bool(row["is_anomaly"])


def test_holiday_gets_its_own_baseline_label():
    row = pd.Series(
        {
            "z": -4.0,
            "dow": 4,
            "settlement_period": 18,
            "pct_vs_expected": -0.2,
            "is_holiday": True,
            "holiday_name": "Christmas Day",
            "last_week_mw": 30000.0,
            "demand_mw": 24000.0,
        }
    )
    reason = build_reason(row)
    assert "holiday baseline (Christmas Day)" in reason
    assert "vs same slot last week" in reason
