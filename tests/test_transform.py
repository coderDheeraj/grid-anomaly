import datetime as dt
import json

import pandas as pd

from pipeline import config, transform


def _chunk(path, rows):
    path.write_text(json.dumps({"data": rows}))


def _row(start, date, period, mw, publish):
    return {
        "startTime": start,
        "settlementDate": date,
        "settlementPeriod": period,
        "quantity": mw,
        "publishTime": publish,
    }


def test_read_raw_dedupes_overlapping_chunks_and_keeps_latest(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RAW_DIR", tmp_path)
    _chunk(
        tmp_path / "a.json",
        [
            _row("2024-01-01T00:00:00Z", "2024-01-01", 1, 30000, "2024-01-01T00:30:00Z"),
            _row("2024-01-01T00:30:00Z", "2024-01-01", 2, 29000, "2024-01-01T01:00:00Z"),
        ],
    )
    _chunk(
        tmp_path / "b.json",
        [_row("2024-01-01T00:30:00Z", "2024-01-01", 2, 29500, "2024-01-01T02:00:00Z")],
    )

    out = transform.read_raw()
    assert len(out) == 2
    assert out.loc[out["settlement_period"] == 2, "demand_mw"].iloc[0] == 29500


def test_build_grid_marks_missing_and_flags_bad_values(monkeypatch):
    monkeypatch.setattr(transform, "holiday_lookup", lambda a, b: {})

    actual = pd.DataFrame(
        [
            {"settlement_date": dt.date(2024, 1, 1), "settlement_period": 1, "start_time": pd.Timestamp("2024-01-01 00:00"), "demand_mw": 30000.0, "publish_time": pd.Timestamp("2024-01-01 00:30")},
            {"settlement_date": dt.date(2024, 1, 1), "settlement_period": 2, "start_time": pd.Timestamp("2024-01-01 00:30"), "demand_mw": 2000.0, "publish_time": pd.Timestamp("2024-01-01 01:00")},
        ]
    )
    grid = transform.build_grid(actual, dt.date(2024, 1, 1), dt.date(2024, 1, 1))
    assert len(grid) == 48
    assert grid.loc[0, "demand_mw"] == 30000.0
    assert pd.isna(grid.loc[1, "demand_mw"])
    assert bool(grid.loc[1, "was_implausible"])
    assert int(grid["is_missing"].sum()) == 47
    assert grid["dow"].iloc[0] == 0


def test_holiday_lookup_has_christmas():
    cal = transform.holiday_lookup(dt.date(2025, 1, 1), dt.date(2025, 12, 31))
    assert "Christmas Day" in cal[dt.date(2025, 12, 25)]
    assert dt.date(2025, 7, 25) not in cal
