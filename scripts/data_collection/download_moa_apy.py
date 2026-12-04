"""Download Ministry of Agriculture district-level Area/Production/Yield data.

Source app: https://moa-land-use-stats.el.r.appspot.com/
Underlying statistics: Directorate of Economics & Statistics / APS (MoA&FW)
Files are hosted on Google Drive links published by the MoA stats web app.
"""

from __future__ import annotations

import argparse

from common import RAW_ROOT, download, setup_logging

log = setup_logging("moa_apy")

# Consolidated cleaned CSV linked from the MoA Agricultural Statistics Web App
CSV_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1fSoBdCeIScjnGV33jBMCA0fITWWl74Jr&export=download&confirm=t"
)
# Zip of original Excel sheets linked from the same app
ZIP_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1xyHDHeQfme9mfrchB5Wa-fQQtstaE9o-&export=download&confirm=t"
)

OUT_DIR = RAW_ROOT / "crop_production"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Re-download even if files exist")
    args = parser.parse_args()

    download(
        CSV_URL,
        OUT_DIR / "moa_district_apy_1997_2020.csv",
        skip_if_exists=not args.force,
        min_bytes=1_000_000,
    )
    download(
        ZIP_URL,
        OUT_DIR / "moa_district_apy_excel_sheets.zip",
        skip_if_exists=not args.force,
        min_bytes=1_000_000,
        expected_magic=b"PK",
    )
    log.info("MoA APY download complete -> %s", OUT_DIR)


if __name__ == "__main__":
    main()
