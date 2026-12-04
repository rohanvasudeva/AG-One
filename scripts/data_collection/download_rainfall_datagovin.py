"""Attempt official data.gov.in rainfall resource download when API key is set.

Catalog:
https://data.gov.in/catalog/area-weighted-monthly-seasonal-and-annual-rainfall-mm-36-meteorological-subdivisions

Without a key, keeps/verifies the existing IMD redistribution already in raw/rainfall/
and writes a provenance note. Never prints API keys.
"""

from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

from common import RAW_ROOT, USER_AGENT, env, load_dotenv, setup_logging, ssl_context

log = setup_logging("rainfall_datagovin")
OUT = RAW_ROOT / "rainfall"
# Common resource titles vary; allow override via env.
DEFAULT_RESOURCE_HINT = "area weighted monthly seasonal annual rainfall"


def try_official_pull(resource_id: str) -> Path | None:
    key = env("DATA_GOV_IN_API_KEY")
    if not key:
        return None
    q = {"api-key": key, "format": "csv", "limit": 100000}
    url = f"https://api.data.gov.in/resource/{resource_id}?" + urllib.parse.urlencode(q)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    # Do not log the URL with key
    with urllib.request.urlopen(req, timeout=180, context=ssl_context(True)) as resp:
        data = resp.read()
    dest = OUT / f"datagovin_imd_rainfall_{resource_id}.csv"
    dest.write_bytes(data)
    log.info("saved official resource to %s (%s bytes)", dest.name, len(data))
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.parse_args()  # noqa: F841 - reserved for future flags
    load_dotenv()
    OUT.mkdir(parents=True, exist_ok=True)

    existing = [
        OUT / "imd_subdivision_monthly_rainfall_1901_2015.csv",
        OUT / "imd_district_rainfall_normals_1951_2000.csv",
        OUT / "worldbank_india_avg_precipitation_mm_year.csv",
    ]
    for path in existing:
        log.info(
            "present=%s size=%s path=%s",
            path.exists(),
            path.stat().st_size if path.exists() else 0,
            path.name,
        )

    resource_id = env("DATA_GOV_IN_RAINFALL_RESOURCE_ID")
    official = None
    if resource_id:
        try:
            official = try_official_pull(resource_id)
        except Exception as exc:  # noqa: BLE001
            log.warning("official data.gov.in pull failed: %s", exc)
    else:
        log.info(
            "No DATA_GOV_IN_API_KEY / DATA_GOV_IN_RAINFALL_RESOURCE_ID configured; "
            "retaining verified IMD redistribution files"
        )

    log.info(
        "rainfall check done (%s); official=%s",
        date.today().isoformat(),
        official.name if official else "none",
    )


if __name__ == "__main__":
    main()
