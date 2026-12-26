import argparse
import logging
import os
import tempfile
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE_URL = "https://www.e2necc.com/home/eggprice"
OUTPUT_FILE = "necc_egg_prices_daily.csv"
RAW_DIR = Path("raw_html")

DEFAULT_START_DATE = date(2009, 1, 1)
DEFAULT_END_DATE = datetime.now(ZoneInfo("Asia/Kolkata")).date()
REQUEST_DELAY_SECONDS = 1
REPORT_ATTEMPTS = 3
DEFAULT_INTERPOLATION_LIMIT_DAYS = 3
logger = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/148.0.0.0 Safari/537.36"
    )
}


def parse_date(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def iter_months(start_date: date, end_date: date):
    year = start_date.year
    month = start_date.month

    while (year, month) <= (end_date.year, end_date.month):
        yield year, month

        if month == 12:
            year += 1
            month = 1
        else:
            month += 1


def download_month(year: int, month: int, session: requests.Session) -> str:
    payload = {
        "ddlMonth": f"{month:02d}",
        "ddlYear": str(year),
        "rblReportType": "DailyReport",
        "btnReport": "Get Sheet",
    }

    response = session.post(
        BASE_URL,
        data=payload,
        headers=HEADERS,
        timeout=60,
    )
    response.raise_for_status()
    return response.text


class InvalidReport(ValueError):
    """The response was received but does not contain the requested prices."""


def clean_price(value: str):
    value = value.strip().replace(",", "")

    if value in {"", "-", "—", "NA", "N/A"}:
        return None

    try:
        return float(value)
    except ValueError:
        return None


def parse_daily_records(
    html: str,
    year: int,
    month: int,
    start_date: date,
    end_date: date,
):
    soup = BeautifulSoup(html, "html.parser")
    for key, expected in (("ddlYear", year), ("ddlMonth", month)):
        choice = soup.select_one(f"select[name={key}] option[selected]")
        if choice and choice.get("value", "").lstrip("0") != str(expected):
            raise InvalidReport(f"Unexpected report date for {year}-{month:02d}")

    # Identify the price sheet by its heading, independent of table styling.
    heading = soup.find(string=lambda s: s and "NECC SUGGESTED EGG PRICES" in s.upper()
                        and s.find_parent("table") is not None)
    table = heading.find_parent("table") if heading else None
    if table is None:
        raise InvalidReport(f"No report table for {year}-{month:02d}")

    current_section = None
    records = []

    for row in table.find_all("tr"):
        cells = row.find_all(["td", "th"])

        if not cells:
            continue

        first_cell_text = cells[0].get_text(" ", strip=True)
        first_cell_upper = first_cell_text.upper()

        if "NECC SUGGESTED EGG PRICES" in first_cell_upper:
            current_section = "NECC"
            continue

        if "PREVAILING PRICES" in first_cell_upper:
            current_section = "PREVAILING"
            continue

        if first_cell_upper.startswith("NAME OF ZONE"):
            continue

        if current_section is None or len(cells) < 5:
            continue

        market = first_cell_text
        day_cells = cells[1:-1]

        for day, cell in enumerate(day_cells, start=1):
            try:
                record_date = date(year, month, day)
            except ValueError:
                continue

            if record_date < start_date or record_date > end_date:
                continue

            records.append(
                {
                    "date": record_date.isoformat(),
                    "year": record_date.year,
                    "month": record_date.month,
                    "day": record_date.day,
                    "market": market,
                    "category": current_section,
                    "price": clean_price(cell.get_text(strip=True)),
                }
            )

    if not any(r["category"] == "NECC" and r["price"] is not None for r in records):
        raise InvalidReport("No published NECC prices")
    return records


def read_month_records(year, month, session, raw_dir, use_cache, start_date, end_date):
    """Retry transport failures and HTML error pages, including HTTP 200 responses."""
    raw_file = raw_dir / f"egg_{year}_{month:02d}.html"
    if use_cache and raw_file.exists():
        try:
            return parse_daily_records(raw_file.read_text(encoding="utf-8"), year, month, start_date, end_date)
        except InvalidReport as exc:
            logger.warning("Ignoring invalid cache %s: %s", raw_file, exc)

    for attempt in range(1, REPORT_ATTEMPTS + 1):
        try:
            print(f"Downloading {year}-{month:02d} (attempt {attempt}/{REPORT_ATTEMPTS})")
            html = download_month(year, month, session)
            records = parse_daily_records(html, year, month, start_date, end_date)
        except (requests.RequestException, InvalidReport) as exc:
            if attempt == REPORT_ATTEMPTS:
                raise
            delay = 2 ** attempt
            logger.warning("NECC %d-%02d: %s. Retrying in %ds", year, month, exc, delay)
            time.sleep(delay)
        else:
            raw_file.write_text(html, encoding="utf-8")
            time.sleep(REQUEST_DELAY_SECONDS)
            return records


def complete_daily_grid(
    df: pd.DataFrame,
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    columns = ["date", "year", "month", "day", "market", "category", "price"]

    if df.empty:
        return pd.DataFrame(columns=columns)

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    market_categories = (
        df[["market", "category"]]
        .drop_duplicates()
        .sort_values(["category", "market"])
    )
    dates = pd.date_range(start_date, end_date, freq="D")

    full_index = pd.DataFrame({"date": dates}).merge(
        market_categories,
        how="cross",
    )

    df = df[["date", "market", "category", "price"]]
    df = full_index.merge(
        df,
        on=["date", "market", "category"],
        how="left",
    )

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["date"] = df["date"].dt.date.astype(str)

    return df[columns]


def add_fill_columns(
    df: pd.DataFrame,
    interpolation_limit_days: int = DEFAULT_INTERPOLATION_LIMIT_DAYS,
) -> pd.DataFrame:
    """Estimate only short, fully bounded gaps in the daily grid."""
    if not 0 <= interpolation_limit_days <= 3:
        raise ValueError("Interpolation limit must be between 0 and 3 days")
    result = df.sort_values(["category", "market", "date"]).copy()
    result["price"] = pd.to_numeric(result["price"], errors="raise")
    result["price_filled"] = result.price
    result["fill_method"] = "observed"
    for _, group in result.groupby(["category", "market"], sort=False):
        prices = group.price
        missing = prices.isna()
        if not missing.any():
            continue
        days = pd.to_datetime(group.date)
        before = days.where(~missing).ffill()
        after = days.where(~missing).bfill()
        gap = (after - before).dt.days - 1
        short = missing & gap.between(1, interpolation_limit_days)
        result.loc[group.index[missing], "fill_method"] = "missing"
        result.loc[group.index[before.isna()], "fill_method"] = "before_first"
        result.loc[group.index[after.isna()], "fill_method"] = "unreported"
        result.loc[group.index[short], "fill_method"] = "linear_interpolation"
        result.loc[group.index[short], "price_filled"] = prices.interpolate(limit_area="inside")[short]
    return result.sort_values(["date", "category", "market"])


def build_daily_dataset(
    start_date: date,
    end_date: date,
    raw_dir: Path,
    use_cache: bool,
    recheck_month: tuple[int, int] | None = None,
) -> pd.DataFrame:
    raw_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    all_records = []

    for year, month in iter_months(start_date, end_date):
        try:
            records = read_month_records(
                year=year,
                month=month,
                session=session,
                raw_dir=raw_dir,
                use_cache=use_cache and (year, month) < (end_date.year, end_date.month),
                start_date=start_date,
                end_date=end_date,
            )
        except (requests.RequestException, InvalidReport) as exc:
            if (year, month) == recheck_month:
                logger.warning("Keeping stored prices for %d-%02d after failed revision check: %s",
                               year, month, exc)
                continue
            raise RuntimeError(f"Failed {year}-{month:02d}: {exc}") from exc
        print(f"  -> {len(records)} daily rows")
        all_records.extend(records)

    columns = ["date", "year", "month", "day", "market", "category", "price"]
    df = pd.DataFrame(all_records, columns=columns)

    if not df.empty:
        df = df.drop_duplicates(subset=KEY, keep="last")
        df = complete_daily_grid(df, start_date, end_date)
        df = df.sort_values(["date", "category", "market"])

    return df


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download NECC egg prices and save daily data."
    )
    parser.add_argument(
        "--start-date",
        type=parse_date,
        default=DEFAULT_START_DATE,
        help="First daily date to include, in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--end-date",
        type=parse_date,
        default=DEFAULT_END_DATE,
        help="Last daily date to include, in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--output",
        default=OUTPUT_FILE,
        help="CSV file path for the daily dataset.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_DIR,
        help="Directory used to store downloaded monthly HTML pages.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Download pages again even if raw HTML already exists.",
    )
    parser.add_argument(
        "--interpolation-limit-days",
        type=int,
        default=DEFAULT_INTERPOLATION_LIMIT_DAYS,
        help="Maximum consecutive missing days to fill with linear interpolation.",
    )
    parser.add_argument("--rebuild", action="store_true",
                        help="Replace the entire output with the requested range.")
    return parser.parse_args()


KEY = ["date", "market", "category"]


def refresh(output: Path, start: date, end: date, raw_dir: Path, *,
            rebuild=False, use_cache=True, limit=DEFAULT_INTERPOLATION_LIMIT_DAYS):
    """Update a snapshot with fresh reports and publish only a validated file."""
    old = None
    recheck_month = None
    fetch_from = start
    if output.exists() and not rebuild:
        previous = pd.read_csv(output, usecols=KEY + ["price"])
        last = parse_date(previous.date.max())
        if end < last:
            raise ValueError("Refusing to shorten an existing snapshot")
        start = parse_date(previous.date.min())
        # Recheck the last published month and its predecessor for revisions.
        fetch_from = max(start, (last.replace(day=1) - timedelta(days=1)).replace(day=1))
        old = previous.dropna(subset=["price"])
        # Only a previously observed, closed month is optional. Always fetch
        # the last snapshot month and every subsequent month, even after a gap.
        recent = old[(old.date >= fetch_from.isoformat()) & (old.category == "NECC")]
        if (recent.date < last.replace(day=1).isoformat()).any():
            recheck_month = (fetch_from.year, fetch_from.month)
        use_cache = False

    fresh = build_daily_dataset(fetch_from, end, raw_dir, use_cache, recheck_month)
    if fresh.empty or not fresh.price.notna().any():
        raise ValueError("No prices downloaded")
    observed = fresh.dropna(subset=["price"])[KEY + ["price"]]
    if old is not None:
        # A blank cell in a later report must never erase an observed quote.
        observed = pd.concat([old, observed], ignore_index=True).drop_duplicates(KEY, keep="last")
        if end > last and observed.date.max() <= last.isoformat():
            raise ValueError("No newer observations available")
        expected = recent.groupby("date").market.nunique().median()
        counts = fresh[(fresh.category == "NECC") & fresh.price.notna()].groupby("date").market.nunique()
        latest = observed.date.max()
        if counts.get(latest, 0) < expected * 0.7 or counts.get(latest, 0) == 0:
            raise ValueError("Latest report has unusually low market coverage")
    if not observed.price.between(0, float("inf"), inclusive="neither").all():
        raise ValueError("Invalid prices in source")
    last_date = parse_date(observed.date.max())
    grid = complete_daily_grid(observed, start, last_date)
    data = add_fill_columns(grid, limit)
    if data.duplicated(KEY).any() or data.price.count() != len(observed):
        raise ValueError("Snapshot failed integrity checks")
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        data.to_csv(temp, index=False, na_rep="NA")
        if output.exists():
            temp.chmod(output.stat().st_mode & 0o777)
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Published {len(data):,} rows through {last_date} with {data.price.count():,} observations")
    return data


def main():
    args = parse_args()
    if args.end_date < args.start_date:
        raise ValueError("end date must be on or after start date")
    refresh(Path(args.output), args.start_date, args.end_date, args.raw_dir,
            rebuild=args.rebuild, use_cache=not args.no_cache, limit=args.interpolation_limit_days)


if __name__ == "__main__":
    main()
