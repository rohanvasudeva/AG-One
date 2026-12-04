"""Build data/processed/dataset_inventory.csv from files under data/raw and data/processed."""

from __future__ import annotations

import csv
import gzip
from pathlib import Path

from common import PROJECT_ROOT, setup_logging

log = setup_logging("inventory")
RAW = PROJECT_ROOT / "data" / "raw"
PROCESSED = PROJECT_ROOT / "data" / "processed"
OUT = PROCESSED / "dataset_inventory.csv"

SOURCE_HINTS = {
    "moa_district": ("MoA&FW / DES", "Government agri stats", "India districts", "1997-2020"),
    "worldbank": ("World Bank", "WDI open data", "India national", "varies"),
    "imd_subdivision": ("IMD / data.gov.in", "Open Gov Data India", "36 subdivisions", "1901-2015"),
    "imd_district": ("IMD", "Rainfall normals", "Districts", "1951-2000 normals"),
    "owid": ("OWID / FAOSTAT", "CC-BY chart data", "India national", "1961-2023"),
    "rbi_table89": ("RBI / MoA", "Handbook table", "States/UTs", "2013-14 to 2021-22"),
    "ppqs": ("PPQS MoA&FW", "Statistical database", "States/UTs", "multi-year"),
    "farmer_in_msp": ("CACP/MoA via farmer.in", "CC BY 4.0 packaging", "All-India MSP", "2026-27"),
    "desagri_msp": ("DESAgri MoA&FW", "Official MSP statement", "All-India", "as on 2025-12-12"),
    "agmarknet_state_monthly": ("Agmarknet / DMI", "Open extract", "States x commodities", "2019-2026"),
    "agmarknet_market_daily": ("Agmarknet / DMI", "Open extract sample", "Markets", "sample window"),
    "upag_msp": ("UPAG / CACP", "Open extract", "All-India crops", "2010-11 onward"),
    "upag_wpi": ("UPAG", "Open extract", "India", "monthly"),
    "shc_": ("MoA&FW SHC (aggregated)", "CC BY 4.0 archive", "States/districts", "2015-2026"),
    "nasa_power": ("NASA POWER", "NASA open research data", "State capitals", "1997-2024"),
    "ahmedpur": ("SHC portal via project-mitti", "Gov SHC export", "Ahmedpur MH", "scheme period"),
}


def hint_for(name: str):
    lower = name.lower()
    for key, vals in SOURCE_HINTS.items():
        if key in lower:
            return vals
    return ("see README", "", "", "")


def profile_csv(path: Path) -> dict:
    opener = gzip.open if path.suffix == ".gz" and path.name.endswith(".csv.gz") else open
    mode = "rt"
    try:
        with opener(path, mode, encoding="utf-8", errors="replace", newline="") as f:  # type: ignore[arg-type]
            reader = csv.reader(f)
            header = next(reader, None)
            if not header:
                return {"records": 0, "columns": 0, "column_names": "", "missing_pct": ""}
            n = 0
            missing = 0
            cells = 0
            for row in reader:
                n += 1
                cells += len(header)
                for i in range(len(header)):
                    if i >= len(row) or str(row[i]).strip() == "":
                        missing += 1
            miss_pct = round(100 * missing / cells, 3) if cells else 0
            return {
                "records": n,
                "columns": len(header),
                "column_names": "|".join(header[:20]),
                "missing_pct": miss_pct,
            }
    except Exception as exc:  # noqa: BLE001
        return {"records": "", "columns": "", "column_names": "", "missing_pct": f"parse_error:{exc}"}


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for root, kind in ((RAW, "raw"), (PROCESSED, "processed")):
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in {".csv", ".xlsx", ".xls", ".pdf", ".zip", ".json", ".gz", ".txt", ".md", ".html"}:
                continue
            # skip large nested scripts/figures noise except csv
            rel = path.relative_to(PROJECT_ROOT).as_posix()
            if "/Figures/" in rel or "/scripts/" in rel or path.name in {".gitkeep", ".gitignore"}:
                continue
            src, license_, geo, years = hint_for(path.name)
            rec = {
                "dataset_name": path.stem,
                "file_path": rel,
                "layer": kind,
                "source": src,
                "download_status": "present",
                "record_count": "",
                "column_count": "",
                "years_available": years,
                "geographic_coverage": geo,
                "missing_value_pct": "",
                "license": license_,
                "notes": "",
                "bytes": path.stat().st_size,
            }
            if path.suffix.lower() == ".csv" or path.name.endswith(".csv.gz"):
                prof = profile_csv(path)
                rec["record_count"] = prof["records"]
                rec["column_count"] = prof["columns"]
                rec["missing_value_pct"] = prof["missing_pct"]
                rec["notes"] = (prof.get("column_names") or "")[:200]
            elif path.stat().st_size == 0:
                rec["download_status"] = "empty"
            rows.append(rec)

    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset_name",
                "file_path",
                "layer",
                "source",
                "download_status",
                "record_count",
                "column_count",
                "years_available",
                "geographic_coverage",
                "missing_value_pct",
                "license",
                "notes",
                "bytes",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    log.info("inventory rows=%s -> %s", len(rows), OUT)


if __name__ == "__main__":
    main()
