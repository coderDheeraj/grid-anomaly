"""streamlit run dashboard/app.py

Just reads the tables the pipeline already built - no fitting in the UI.
"""

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline import config, db  # noqa: E402

st.set_page_config(page_title="GB demand anomalies", page_icon=":zap:", layout="wide")


@st.cache_data(ttl=300)
def load_scored():
    df = db.query(
        """
        SELECT settlement_date, settlement_period, demand_mw, expected_mw, z, pct_vs_expected,
               is_anomaly, is_holiday, holiday_name, episode_id, reason
        FROM demand_scored
        WHERE split = 'eval'
        ORDER BY settlement_date, settlement_period
        """
    )
    df["settlement_date"] = pd.to_datetime(df["settlement_date"])
    df["ts"] = df["settlement_date"] + pd.to_timedelta((df["settlement_period"] - 1) * 30, unit="m")
    return df


@st.cache_data(ttl=300)
def load_backtest():
    path = config.REPORTS_DIR / "backtest_summary.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


scored = load_scored()
backtest = load_backtest()

st.title("GB electricity demand: what's abnormal?")
st.caption(
    "Elexon half-hourly national demand (ATL), scored against a baseline of "
    "season + weekday x half-hour + bank holidays + recent level. Red dots are flags (|z| > "
    f"{config.THRESHOLD})."
)

flags = scored.loc[scored["is_anomaly"]]
episodes = (
    flags.groupby("episode_id")
    .agg(date=("settlement_date", "min"), half_hours=("z", "size"), peak_reason=("reason", "first"), peak_z=("z", lambda s: s.abs().max()))
    .sort_values("peak_z", ascending=False)
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Eval period ends", scored["settlement_date"].max().strftime("%d %b %Y"))
c2.metric("Flagged half-hours", f"{len(flags):,}", f"{flags.shape[0] / max(len(scored), 1):.2%} of eval")
c3.metric("Episodes", f"{len(episodes):,}")
c4.metric("Sundays flagged", f"{flags['ts'].dt.day_of_week.eq(6).mean():.0%}", "share of all flags", delta_color="off")

mode = st.radio("Window", ["Recent", "An episode"], horizontal=True, label_visibility="collapsed")

if mode == "Recent":
    end = scored["ts"].max()
    start = end - pd.Timedelta(days=30)
else:
    options = {
        f"{r.date:%d %b %Y} - {int(r.half_hours)} slots - {r.peak_reason[:70]}": int(idx)
        for idx, r in episodes.iterrows()
    }
    choice = st.selectbox("Episode (worst first)", list(options))
    ep_id = options[choice]
    ep_date = episodes.loc[ep_id, "date"]
    start = ep_date - pd.Timedelta(days=1)
    end = ep_date + pd.Timedelta(days=2)

win = scored.loc[(scored["ts"] >= start) & (scored["ts"] < end)].copy()

base = alt.Chart(win)
tooltip = [
    alt.Tooltip("ts:T", title="Time (UK)", format="%a %d %b %H:%M"),
    alt.Tooltip("demand_mw:Q", title="MW", format=",.0f"),
    alt.Tooltip("expected_mw:Q", title="expected", format=",.0f"),
    alt.Tooltip("pct_vs_expected:Q", title="vs expected", format="+.1%"),
]
expected = base.mark_line(color="#9aa0a6", strokeDash=[5, 3]).encode(
    x=alt.X("ts:T", title=None), y=alt.Y("expected_mw:Q", title="demand (MW)", scale=alt.Scale(zero=False))
)
actual = base.mark_line(color="#1f4e79", strokeWidth=1.6).encode(
    x="ts:T", y=alt.Y("demand_mw:Q", scale=alt.Scale(zero=False)), tooltip=tooltip
)
dots = base.transform_filter(alt.datum.is_anomaly).mark_circle(size=80, color="#d1495b").encode(
    x="ts:T",
    y="demand_mw:Q",
    tooltip=tooltip + [alt.Tooltip("reason:N", title="why")],
)
st.altair_chart(
    alt.layer(expected, actual, dots)
    .properties(height=420)
    .resolve_scale(y="shared")
    .interactive(),
    width="stretch",
)

win_flags = win.loc[win["is_anomaly"]].copy()
if len(win_flags):
    win_flags["when"] = win_flags["ts"].dt.strftime("%a %d %b %H:%M")
    win_flags["vs expected"] = win_flags["pct_vs_expected"].map("{:+.0%}".format)
    st.subheader("Flags in this window")
    st.dataframe(
        win_flags[["when", "demand_mw", "expected_mw", "z", "vs expected", "reason"]]
        .rename(columns={"demand_mw": "MW", "expected_mw": "expected", "z": "z"})
        .round(1),
        hide_index=True,
        width="stretch",
    )
else:
    st.caption("No flags in this window.")

st.subheader("Does it just flag every Sunday?")
st.caption(
    "The same data, four rules. Rates are the share of half-hours flagged inside each group. "
    "The weekday-blind baseline is the same model with the weekday term removed."
)
if len(backtest):
    show = backtest.copy()
    for col in ("pct_flagged", "sunday_flag_rate", "saturday_flag_rate", "weekday_flag_rate", "holiday_flag_rate", "weekend_share_of_flags"):
        show[col] = show[col].map(lambda v: f"{v:.1%}" if pd.notna(v) else "-")
    st.dataframe(show, hide_index=True, width="stretch")
else:
    st.info("Run `python -m pipeline.run all` to write reports/backtest_summary.csv")

st.caption(
    "How the baseline is built: log demand, then medians for day-of-year, weekday, half-hour, "
    "weekday x half-hour and bank holidays, plus a trailing 14-day level. z is the residual over "
    "a robust sigma per half-hour and season. Readings more than 10 sigma out are treated as "
    "feed glitches, not events."
)
