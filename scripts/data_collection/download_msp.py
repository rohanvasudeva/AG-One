"""Download Minimum Support Price (MSP) materials.

1) Official DESAgri PDF statement (MoA&FW)
2) Machine-readable CSV for 2026-27 season from farmer.in (CACP/MoA)
"""

from __future__ import annotations

import argparse

from common import RAW_ROOT, download, setup_logging

log = setup_logging("msp")
OUT_DIR = RAW_ROOT / "market_prices"

DESAGRI_PDF = (
    "https://desagri.gov.in/wp-content/uploads/2025/12/"
    "MSP-Statement_English_As-on-12.12.2025.pdf"
)
FARMER_CSV = "https://farmer.in/datasets/india-msp-2026-27.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    download(
        DESAGRI_PDF,
        OUT_DIR / "desagri_msp_statement_english_2025-12-12.pdf",
        skip_if_exists=not args.force,
        min_bytes=10_000,
        expected_magic=b"%PDF",
        verify_ssl=False,
    )
    download(
        FARMER_CSV,
        OUT_DIR / "farmer_in_msp_2026_27.csv",
        skip_if_exists=not args.force,
        min_bytes=200,
    )
    log.info("MSP materials saved under %s", OUT_DIR)


if __name__ == "__main__":
    main()
