"""Download agricultural market price extracts with Agmarknet / UPAg lineage.

Official live API on data.gov.in requires DATA_GOV_IN_API_KEY:
  resource 9ef84268-d588-465a-a308-a864a43d0070
  (Current Daily Price of Various Commodities from Various Markets)

This script:
1) Optionally pages the official API when a key is present.
2) Always downloads open gzipped extracts maintained from public Agmarknet/UPAg
   endpoints (herrrickshaw/india-mandi-arrivals), then gunzips for convenience.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

from common import RAW_ROOT, USER_AGENT, download, env, load_dotenv, setup_logging, ssl_context

log = setup_logging("market")
OUT = RAW_ROOT / "market_prices"

MIRRORS = [
    (
        "https://raw.githubusercontent.com/herrrickshaw/india-mandi-arrivals/main/data/agmarknet/state_monthly.csv.gz",
        "agmarknet_state_monthly.csv.gz",
    ),
    (
        "https://raw.githubusercontent.com/herrrickshaw/india-mandi-arrivals/main/data/agmarknet/market_daily_sample.csv.gz",
        "agmarknet_market_daily_sample.csv.gz",
    ),
    (
        "https://raw.githubusercontent.com/herrrickshaw/india-mandi-arrivals/main/data/upag/msp.csv.gz",
        "upag_msp_historical.csv.gz",
    ),
    (
        "https://raw.githubusercontent.com/herrrickshaw/india-mandi-arrivals/main/data/upag/wpi_monthly.csv.gz",
        "upag_wpi_monthly.csv.gz",
    ),
]

RESOURCE_ID = "9ef84268-d588-465a-a308-a864a43d0070"


def gunzip_to_csv(gz_path: Path) -> Path | None:
    """Expand gzip to CSV and drop the .gz to avoid duplicate storage."""
    if not gz_path.name.endswith(".gz"):
        return None
    out = gz_path.with_suffix("")
    with gzip.open(gz_path, "rb") as src, out.open("wb") as dst:
        dst.write(src.read())
    gz_path.unlink(missing_ok=True)
    log.info("gunzipped %s -> %s (%s bytes)", gz_path.name, out.name, out.stat().st_size)
    return out


def fetch_datagovin_sample(limit: int = 1000) -> Path | None:
    load_dotenv()
    key = env("DATA_GOV_IN_API_KEY")
    if not key:
        log.info("DATA_GOV_IN_API_KEY not set; skipping live Agmarknet API pull")
        return None
    offset = 0
    out = OUT / "datagovin_agmarknet_current_daily_prices.csv"
    rows = []
    header = None
    while True:
        q = {
            "api-key": key,
            "format": "json",
            "limit": limit,
            "offset": offset,
        }
        url = f"https://api.data.gov.in/resource/{RESOURCE_ID}?" + urllib.parse.urlencode(q)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=120, context=ssl_context(True)) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        records = payload.get("records") or []
        if not records:
            break
        if header is None:
            header = list(records[0].keys())
        rows.extend(records)
        total = int(payload.get("total") or 0)
        offset += limit
        log.info("data.gov.in offset=%s fetched=%s total=%s", offset, len(rows), total)
        if offset >= total or len(records) < limit:
            break
        time.sleep(0.5)
    if not rows or not header:
        return None
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    log.info("saved %s rows -> %s", len(rows), out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    for url, name in MIRRORS:
        csv_name = name[:-3] if name.endswith(".gz") else name
        csv_path = OUT / csv_name
        if csv_path.exists() and not args.force and csv_path.stat().st_size > 500:
            log.info("skip existing %s", csv_path.name)
            continue
        path = download(url, OUT / name, skip_if_exists=False, min_bytes=500, expected_magic=b"\x1f\x8b")
        gunzip_to_csv(path)

    fetch_datagovin_sample()


if __name__ == "__main__":
    main()
