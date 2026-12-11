"""Discover Roman WFI calibrated products created on a UTC calendar day."""

import argparse
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
import logging
import os

from astroquery.mast import MastMissions


LOG = logging.getLogger(__name__)
PAGE_SIZE = 1000
QUERY_COLUMNS = (
    "fileSetName",
    "exposure_start_time",
    "productLevel",
    "product_type",
    "instrument_name",
    "exposure_type",
    "detector",
    "optical_element",
    "filedate",
)


@dataclass(frozen=True)
class DiscoveredProduct:
    filename: str
    dataset: str
    exposure_start: datetime
    file_created: datetime
    detector: str
    optical_element: str


def previous_utc_day(now: datetime | None = None) -> date:
    """Return the preceding UTC calendar day."""
    if now is None:
        now = datetime.now(timezone.utc)
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("The current time must be timezone-aware")
    return now.astimezone(timezone.utc).date() - timedelta(days=1)


def _utc_datetime(value: object) -> datetime:
    if value is None or str(value).strip() in ("", "--"):
        print(f"MAST returned a missing time, value: {value}")
        #raise ValueError("MAST returned a missing file creation time")
        return None
    try:
        parsed = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"Invalid MAST file creation time: {value!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _required_text(row, column: str) -> str:
    value = str(row[column]).strip()
    if value in ("", "--", "None"):
        raise ValueError(f"MAST returned a missing {column}")
    return value


def discover_products_from_date(mission, day: date) -> list[DiscoveredProduct]:
    """Return calibrated WFI imaging products created during *day* in UTC.

    The mission argument is a configured ``MastMissions`` instance. MAST's
    search date range is inclusive, so rows at the next midnight are excluded
    locally to make the requested interval half-open.
    """
    start = datetime.combine(day, time.min, tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    date_range = (
        f"{start.strftime('%Y-%m-%d %H:%M:%S')}.."
        f"{end.strftime('%Y-%m-%d %H:%M:%S')}"
    )
    
    results = []
    seen = set()
    offset = 0
    while True:
        rows = mission.query_criteria(
            productLevel='2',
            exposure_type="WFI_IMAGE",
            exposure_start_time=date_range,
            select_cols=list(QUERY_COLUMNS),
            limit=PAGE_SIZE,
            offset=offset,
        )
        for row in rows:
            created = _utc_datetime(row["filedate"])
            started = _utc_datetime(row["exposure_start_time"])
            dataset = _required_text(row, "fileSetName")
            detector = _required_text(row, "detector")
            optical_element = _required_text(row, "optical_element")
            filename = dataset + '_cal.asdf'
            key = (dataset, detector, optical_element)
            if key in seen:
                LOG.warning(f"Duplicate MAST search result for {key}")
            else:
                seen.add(key)

            results.append(
                DiscoveredProduct(filename, dataset, started, created, detector, optical_element)
            )
        if len(rows) < PAGE_SIZE:
            break
        LOG.info(f"L. Read in {len(results)} files but have not finished query. Continuing")
        print(f"p. Read in {len(results)} files but have not finished query. Continuing")
        offset += len(rows)
        
    LOG.info("Found %d calibrated products created on %s UTC", len(results), day)
    return results

def discover_products_from_visit(mission, visit_id: str) -> list[DiscoveredProduct]:
    """Return calibrated WFI imaging products associated with the given *visit_id*.

    The mission argument is a configured ``MastMissions`` instance.
    """
    
    results = []
    seen = set()
    offset = 0
    while True:
        rows = mission.query_criteria(
            fileSetName=f'r{visit_id}*',
            select_cols=list(QUERY_COLUMNS),
            limit=PAGE_SIZE,
            offset=offset,
        )
        for row in rows:
            created = _utc_datetime(row["filedate"])
            started = _utc_datetime(row["exposure_start_time"])
            dataset = _required_text(row, "fileSetName")
            detector = _required_text(row, "detector")
            optical_element = _required_text(row, "optical_element")
            filename = dataset + '_cal.asdf'
            key = (dataset, detector, optical_element)
            if key in seen:
                LOG.warning(f"Duplicate MAST search result for {key}")
            else:
                seen.add(key)

            results.append(
                DiscoveredProduct(filename, dataset, started, created, detector, optical_element)
            )
        if len(rows) < PAGE_SIZE:
            break
        LOG.info(f"L. Read in {len(results)} files but have not finished query. Continuing")
        print(f"p. Read in {len(results)} files but have not finished query. Continuing")
        offset += len(rows)
        
    LOG.info("Found %d calibrated products from visit_id = %s ", len(results), visit_id)
    return results

def discover_products(mission, input: str|date) -> list[DiscoveredProduct]:
    if isinstance(input, str):
        return discover_products_from_visit(mission, input)
    if isinstance(input, date):
        return discover_products_from_date(mission, input)
    raise ValueError("Input must be either a visit_id (str) or a date (datetime object)")

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--date",
        type=date.fromisoformat,
        default=None,
        help="UTC creation date (YYYY-MM-DD); defaults to the previous UTC day",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    token = os.environ.get("MAST_API_TOKEN")
    if not token:
        raise RuntimeError("Set MAST_API_TOKEN to a valid MAST API token")
    mission = MastMissions(mission="roman")
    mission.login(token=token)
    for product in discover_products(mission, args.date or previous_utc_day()):
        print(product.filename)


if __name__ == "__main__":
    main()
