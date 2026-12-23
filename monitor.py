"""Read-only scheduled checks. A nonzero exit is a failed Actions check."""
import argparse
import csv
from datetime import date
from pathlib import Path

import requests

from operations import freshness


def inspect_csv(path):
    last = None
    markets = set()
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["category"] != "NECC" or row["price"] in ("", "NA"):
                continue
            day = row["date"]
            if last is None or day > last:
                last = day
                markets.clear()
            if day == last and float(row["price"]) > 0:
                markets.add(row["market"])
    if not markets:
        raise ValueError("No observed NECC quotes")
    return date.fromisoformat(last), len(markets)


def check(path, base_url="", today=None):
    last, count = inspect_csv(path)
    print(f"Latest NECC report {last}, {count} observed markets")
    if not freshness(last, today)["fresh"]:
        raise ValueError(f"Snapshot is stale or future dated ({last})")
    if not base_url:
        return
    url = base_url.rstrip("/")
    response = requests.get(url + "/health", timeout=100)
    response.raise_for_status()
    health = response.json()
    if health.get("status") != "ok" or not health.get("fresh") or health.get("last_refresh_failed"):
        raise ValueError("API health reports stale data or a failed refresh")
    report = requests.get(url + "/analytics/dashboard", params={"days": 7}, timeout=30)
    report.raise_for_status()
    overview = report.json()
    served = date.fromisoformat(overview["latest"]["date"])
    if served < last or served.isoformat() != health["last_observation"]:
        raise ValueError(f"Dashboard {served} and latest report {last} disagree")
    if not overview["snapshot"] or (served == last and len(overview["snapshot"]) != count):
        raise ValueError("Dashboard market coverage does not match the snapshot")
    print(f"API {health['version']} serving {served}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="")
    args = parser.parse_args()
    try:
        check(Path(__file__).with_name("necc_egg_prices_daily.csv"), args.url)
    except (ValueError, KeyError, OSError) as exc:
        raise SystemExit(f"Price monitoring failed. {exc}") from exc
