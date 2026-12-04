"""Download Our World in Data fertilizer-total-use series and keep India rows.

Upstream source of the series: FAOSTAT Fertilizers by Nutrient (RFN),
processed by Our World in Data.
Chart: https://ourworldindata.org/grapher/fertilizer-total-use
"""

from __future__ import annotations

import argparse
import csv
import io
import urllib.request

from common import RAW_ROOT, USER_AGENT, setup_logging, ssl_context

log = setup_logging("owid_fertilizer")
URL = (
    "https://ourworldindata.org/grapher/fertilizer-total-use.csv"
    "?v=1&csvType=full&useColumnShortNames=false"
)
OUT = RAW_ROOT / "fertilizers" / "owid_india_fertilizer_total_use.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if OUT.exists() and not args.force:
        log.info("skip existing %s", OUT)
        return

    req = urllib.request.Request(URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120, context=ssl_context(True)) as resp:
        text = resp.read().decode("utf-8")

    reader = csv.DictReader(io.StringIO(text))
    fieldnames = reader.fieldnames or []
    india_rows = [
        row
        for row in reader
        if (row.get("Entity") or row.get("Country") or "").strip() == "India"
    ]
    if not india_rows:
        raise RuntimeError("no India rows found in OWID fertilizer CSV")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(india_rows)
    log.info("saved %s India rows -> %s", len(india_rows), OUT)


if __name__ == "__main__":
    main()
