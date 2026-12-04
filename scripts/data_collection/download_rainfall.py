"""Download IMD rainfall datasets redistributed from open mirrors.

Primary / official origins:
- India Meteorological Department (IMD)
- Open Government Data Platform India catalog:
  https://data.gov.in/catalog/area-weighted-monthly-seasonal-and-annual-rainfall-mm-36-meteorological-subdivisions

The CSV files below are public redistributions of that IMD/data.gov.in content.
Prefer re-downloading from data.gov.in with DATA_GOV_IN_API_KEY when available.
"""

from __future__ import annotations

import argparse

from common import RAW_ROOT, download, env, load_dotenv, setup_logging

log = setup_logging("rainfall")

OUT_DIR = RAW_ROOT / "rainfall"

# Public GitHub mirrors of the IMD subdivision monthly series (1901–2015)
SUBDIV_URL = (
    "https://raw.githubusercontent.com/rajiv8/Rainfall-Prediction/master/"
    "rainfall%20in%20india%201901-2015.csv"
)
# District rainfall normals (1951–2000 climatology), same IMD lineage
DISTRICT_NORMALS_URL = (
    "https://raw.githubusercontent.com/vatika17/chetak/main/data/"
    "district%20wise%20rainfall%20normal.csv"
)


def try_data_gov_in(resource_id: str, dest_name: str) -> bool:
    """Optional authenticated pull from data.gov.in resource API."""
    load_dotenv()
    key = env("DATA_GOV_IN_API_KEY")
    if not key:
        log.info("DATA_GOV_IN_API_KEY not set; skipping live data.gov.in resource pull")
        return False
    url = (
        f"https://api.data.gov.in/resource/{resource_id}"
        f"?api-key={key}&format=csv&limit=100000"
    )
    try:
        download(url, OUT_DIR / dest_name, skip_if_exists=False, min_bytes=100)
        return True
    except Exception as exc:  # noqa: BLE001
        log.warning("data.gov.in pull failed for %s: %s", resource_id, exc)
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    download(
        SUBDIV_URL,
        OUT_DIR / "imd_subdivision_monthly_rainfall_1901_2015.csv",
        skip_if_exists=not args.force,
        min_bytes=100_000,
    )
    download(
        DISTRICT_NORMALS_URL,
        OUT_DIR / "imd_district_rainfall_normals_1951_2000.csv",
        skip_if_exists=not args.force,
        min_bytes=10_000,
    )

    # Resource IDs change on data.gov.in; leave as optional override via env.
    resource_id = env("DATA_GOV_IN_RAINFALL_RESOURCE_ID")
    if resource_id:
        try_data_gov_in(resource_id, "datagovin_imd_rainfall_resource.csv")

    log.info(
        "Note: IMD near-real-time APIs (api.imd.gov.in) currently return 401 without credentials. "
        "Historical gridded products require registration at https://dsp.imdpune.gov.in/"
    )


if __name__ == "__main__":
    main()
