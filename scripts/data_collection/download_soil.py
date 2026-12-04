"""Download verified Indian soil nutrient datasets.

Zenodo India-SHC-quality-assessment aggregates (CC BY 4.0):
https://doi.org/10.5281/zenodo.24269013

Plus Ahmedpur (Maharashtra) sample-level SHC CSV from project-mitti.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path

from common import RAW_ROOT, download, setup_logging

log = setup_logging("soil")
OUT = RAW_ROOT / "soil"

ZENODO_ZIP = (
    "https://zenodo.org/api/records/24269013/files/"
    "khushbuphd504-hue/India-SHC-quality-assessment-v1.0.0.zip/content"
)
AHMEDPUR = (
    "https://raw.githubusercontent.com/knickhill/project-mitti/master/data/NSVW-ahmedpur.csv"
)


def flatten_key_csvs(extract_root: Path) -> None:
    mapping = {
        "district_allcycles_summary.csv": "shc_district_npk_ph_oc_allcycles_summary.csv",
        "district_cycle_summary.csv": "shc_district_npk_ph_oc_by_cycle_summary.csv",
        "state_summary.csv": "shc_state_npk_ph_oc_summary.csv",
        "state_cycle_summary.csv": "shc_state_npk_ph_oc_by_cycle_summary.csv",
        "national_summary.csv": "shc_national_npk_ph_oc_summary.csv",
        "national_cycle_summary.csv": "shc_national_npk_ph_oc_by_cycle_summary.csv",
    }
    for src in extract_root.rglob("*.csv"):
        dest_name = mapping.get(src.name)
        if dest_name:
            dest = OUT / dest_name
            shutil.copy2(src, dest)
            log.info("saved %s", dest.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    zip_path = OUT / "india_shc_quality_assessment_v1.0.0.zip"
    download(ZENODO_ZIP, zip_path, skip_if_exists=not args.force, min_bytes=100_000, expected_magic=b"PK")

    with tempfile.TemporaryDirectory() as tmp:
        extract_dir = Path(tmp) / "extract"
        extract_dir.mkdir()
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extract_dir)
        flatten_key_csvs(extract_dir)

    download(
        AHMEDPUR,
        OUT / "shc_ahmedpur_maharashtra_mitti.csv",
        skip_if_exists=not args.force,
        min_bytes=10_000,
    )
    log.info("soil download complete")


if __name__ == "__main__":
    main()
