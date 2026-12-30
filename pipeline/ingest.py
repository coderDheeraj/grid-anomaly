"""Pull half-hourly GB demand from Elexon and keep the raw JSON on disk.

One file per 7-day chunk. Already-downloaded chunks are skipped, so a run
that dies half way resumes where it stopped.
"""

import datetime as dt
import json
import time

import requests

from . import config

UA = "grid-anomaly-watch/1.0 (portfolio project; no auth)"


def chunks(start: dt.date, end: dt.date):
    cur = dt.datetime(start.year, start.month, start.day, tzinfo=dt.timezone.utc)
    stop = dt.datetime(end.year, end.month, end.day, tzinfo=dt.timezone.utc) + dt.timedelta(days=1)

    while cur < stop:
        nxt = min(cur + dt.timedelta(days=config.CHUNK_DAYS), stop)
        yield cur, nxt
        cur = nxt


def chunk_path(start: dt.datetime):
    return config.RAW_DIR / f"{start:%Y%m%d}.json"


def _get(session, url: str, params: dict):
    for attempt in range(4):
        try:
            r = session.get(url, params=params, timeout=45)
        except requests.RequestException as e:
            if attempt == 3:
                raise
            print(f"  network hiccup ({e.__class__.__name__}), retry {attempt + 1}")
            time.sleep(2 ** attempt)
            continue

        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504) and attempt < 3:
            time.sleep(2 ** attempt)
            continue
        raise RuntimeError(f"{r.status_code} from {r.url}: {r.text[:200]}")

    raise RuntimeError("gave up retrying")


def ingest(end: dt.date | None = None, start: dt.date | None = None) -> dict:
    start = start or config.START
    end = end or config.end_date()
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers["User-Agent"] = UA

    fetched = cached = 0
    rows = 0

    for frm, to in chunks(start, end):
        path = chunk_path(frm)
        if path.exists() and path.stat().st_size > 50:
            cached += 1
            continue

        payload = _get(
            session,
            config.API_URL,
            {
                "from": frm.strftime("%Y-%m-%dT%H:%MZ"),
                "to": to.strftime("%Y-%m-%dT%H:%MZ"),
                "format": "json",
            },
        )
        data = payload.get("data", [])
        if not data:
            # neither an error nor a file worth keeping
            print(f"  no rows for {frm:%Y-%m-%d} .. {to:%Y-%m-%d}")
            continue

        path.write_text(json.dumps(payload))
        fetched += 1
        rows += len(data)
        time.sleep(0.12)

    print(f"ingest: {fetched} chunks fetched ({rows} rows), {cached} already cached")
    return {"fetched": fetched, "cached": cached, "rows": rows}
