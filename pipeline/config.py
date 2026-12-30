import datetime as dt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "atl"
DB_PATH = DATA_DIR / "demand.duckdb"
REPORTS_DIR = ROOT / "reports"

# Elexon BMRS "actual total demand" (ATL). Free, no key. Half-hourly, MW.
API_URL = "https://data.elexon.co.uk/bmrs/api/v1/demand/actual/total"

# API caps a request at 7 inclusive days, so ingest walks the range in weeks.
CHUNK_DAYS = 7

# ATL starts around Oct 2023, first full month is Nov 2023.
START = dt.date(2023, 11, 1)
TRAIN_END = dt.date(2025, 10, 31)  # fit on ~2 years, score everything after

THRESHOLD = 3.5
# beyond this many robust sigmas it stops being grid behaviour and starts being
# a metering hole. Those rows get is_glitch=True and are not reported as events.
GLITCH_Z = 10.0


def end_date() -> dt.date:
    """Last complete UTC day. Data for today is still filling in."""
    return dt.datetime.now(dt.timezone.utc).date() - dt.timedelta(days=1)
