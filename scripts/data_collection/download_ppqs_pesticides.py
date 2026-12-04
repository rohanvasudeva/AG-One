"""Download pesticide demand/consumption Excel files from PPQS (MoA&FW).

Source: https://ppqs.gov.in/statistical-database
Directorate of Plant Protection, Quarantine & Storage.
"""

from __future__ import annotations

import argparse

from common import RAW_ROOT, download, setup_logging

log = setup_logging("ppqs")

BASE = "https://ppqs.gov.in/sites/default/files/"
FILES = [
    "01_state-wise_demand_of_chemical_pesticides_0.xlsx",
    "02_state-wise_demand_of_bio-pesticides_0.xlsx",
    "03_state-wise_consumption_of_chemical_pesticides_0.xlsx",
    "04_state-wise_consumption_of_bio-pesticides_0.xlsx",
]
OUT_DIR = RAW_ROOT / "pesticides"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    for name in FILES:
        download(
            BASE + name,
            OUT_DIR / name,
            skip_if_exists=not args.force,
            min_bytes=5_000,
            expected_magic=b"PK",
            verify_ssl=False,  # some PPQS cert chains fail on stock Windows CA store
        )
    log.info("PPQS pesticide files saved under %s", OUT_DIR)


if __name__ == "__main__":
    main()
