"""Reproducible cleaning for MoA district APY CSV.

- Preserves raw file untouched
- Trims whitespace on all string fields and column names
- Does NOT impute missing production/district values
- Adds derived yield_from_prod_area when area>0 and production present
- Writes quality report under data/processed/
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from common import PROCESSED_ROOT, PROJECT_ROOT, RAW_ROOT, setup_logging

log = setup_logging("clean_moa")

RAW = RAW_ROOT / "crop_production" / "moa_district_apy_1997_2020.csv"
OUT = PROCESSED_ROOT / "moa_district_apy_1997_2020_cleaned.csv"
REPORT = PROCESSED_ROOT / "moa_apy_quality_report.json"


def to_float(value: str):
    value = (value or "").strip()
    if value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return "INVALID"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()

    if not args.input.exists():
        raise SystemExit(f"missing input {args.input}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)

    with args.input.open(newline="", encoding="utf-8", errors="replace") as fin:
        reader = csv.DictReader(fin)
        raw_fields = reader.fieldnames or []
        fields = [c.strip() for c in raw_fields]
        out_fields = fields + ["yield_from_prod_area", "yield_abs_diff", "yield_rel_diff"]

        stats = {
            "input": str(args.input.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "output": str(args.output.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "n_rows": 0,
            "missing": Counter(),
            "invalid_numeric": Counter(),
            "negative_numeric": Counter(),
            "duplicate_key_rows": 0,
            "yield_vs_prod_area": {
                "compared": 0,
                "median_abs_diff": None,
                "pct_abs_diff_gt_0_01": None,
                "pct_abs_diff_gt_1": None,
            },
            "years": Counter(),
            "states": Counter(),
            "seasons": Counter(),
            "crops": Counter(),
        }
        seen_keys = set()
        abs_diffs = []

        with args.output.open("w", newline="", encoding="utf-8") as fout:
            writer = csv.DictWriter(fout, fieldnames=out_fields)
            writer.writeheader()
            for raw in reader:
                row = {fields[i]: (raw.get(raw_fields[i]) or "").strip() for i in range(len(fields))}
                stats["n_rows"] += 1
                for col in fields:
                    if row[col] == "":
                        stats["missing"][col] += 1

                area = to_float(row.get("area_ha", ""))
                prod = to_float(row.get("production_tonnes", ""))
                yld = to_float(row.get("yield_tonnes_ha", ""))
                for name, val in (
                    ("area_ha", area),
                    ("production_tonnes", prod),
                    ("yield_tonnes_ha", yld),
                ):
                    if val == "INVALID":
                        stats["invalid_numeric"][name] += 1
                    elif isinstance(val, float) and val < 0:
                        stats["negative_numeric"][name] += 1

                derived = ""
                abs_diff = ""
                rel_diff = ""
                if isinstance(area, float) and area > 0 and isinstance(prod, float):
                    derived_v = prod / area
                    derived = f"{derived_v:.10g}"
                    if isinstance(yld, float):
                        d = abs(yld - derived_v)
                        abs_diffs.append(d)
                        abs_diff = f"{d:.10g}"
                        if derived_v != 0:
                            rel_diff = f"{(d / abs(derived_v)):.10g}"
                        stats["yield_vs_prod_area"]["compared"] += 1

                key = (row.get("year"), row.get("state"), row.get("district"), row.get("season"), row.get("crop"))
                if key in seen_keys:
                    stats["duplicate_key_rows"] += 1
                else:
                    seen_keys.add(key)

                stats["years"][row.get("year", "")] += 1
                stats["states"][row.get("state", "")] += 1
                stats["seasons"][row.get("season", "")] += 1
                stats["crops"][row.get("crop", "")] += 1

                row["yield_from_prod_area"] = derived
                row["yield_abs_diff"] = abs_diff
                row["yield_rel_diff"] = rel_diff
                writer.writerow(row)

    if abs_diffs:
        abs_diffs.sort()
        mid = abs_diffs[len(abs_diffs) // 2]
        stats["yield_vs_prod_area"]["median_abs_diff"] = mid
        stats["yield_vs_prod_area"]["pct_abs_diff_gt_0_01"] = (
            100 * sum(1 for d in abs_diffs if d > 0.01) / len(abs_diffs)
        )
        stats["yield_vs_prod_area"]["pct_abs_diff_gt_1"] = (
            100 * sum(1 for d in abs_diffs if d > 1) / len(abs_diffs)
        )

    serial = {
        **stats,
        "missing": dict(stats["missing"]),
        "invalid_numeric": dict(stats["invalid_numeric"]),
        "negative_numeric": dict(stats["negative_numeric"]),
        "n_years": len([k for k in stats["years"] if k]),
        "n_states": len([k for k in stats["states"] if k]),
        "n_seasons": len([k for k in stats["seasons"] if k]),
        "n_crops": len([k for k in stats["crops"] if k]),
        "year_min": min((k for k in stats["years"] if k), default=None),
        "year_max": max((k for k in stats["years"] if k), default=None),
        "note": "Missing values were not imputed. Raw file unchanged.",
    }
    # drop bulky counters from JSON
    for bulky in ("years", "states", "seasons", "crops"):
        serial.pop(bulky, None)

    REPORT.write_text(json.dumps(serial, indent=2), encoding="utf-8")
    log.info("cleaned %s rows -> %s", stats["n_rows"], args.output)
    log.info("quality report -> %s", REPORT)


if __name__ == "__main__":
    main()
