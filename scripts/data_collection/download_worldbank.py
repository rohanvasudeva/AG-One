"""Download India agricultural indicators from the World Bank API.

API docs: https://datahelpdesk.worldbank.org/knowledgebase/articles/889392
No API key required for the public indicator API.
"""

from __future__ import annotations

import argparse
import csv
import json
import urllib.request

from common import RAW_ROOT, USER_AGENT, setup_logging, ssl_context

log = setup_logging("worldbank")

INDICATORS = {
    "AG.YLD.CREL.KG": ("crop_production", "worldbank_india_cereal_yield_kg_per_ha.csv"),
    "AG.PRD.CROP.XD": ("crop_production", "worldbank_india_crop_production_index.csv"),
    "AG.LND.CROP.ZS": ("crop_production", "worldbank_india_permanent_cropland_pct.csv"),
    "AG.CON.FERT.ZS": ("fertilizers", "worldbank_india_fertilizer_consumption_kg_per_ha_arable.csv"),
    "AG.LND.AGRI.ZS": ("irrigation", "worldbank_india_agricultural_land_pct.csv"),
    "AG.LND.IRIG.AG.ZS": ("irrigation", "worldbank_india_agricultural_irrigated_land_pct.csv"),
    "ER.H2O.FWAG.ZS": (
        "irrigation",
        "worldbank_india_annual_freshwater_withdrawals_agriculture_pct.csv",
    ),
    "AG.LND.PRCP.MM": ("rainfall", "worldbank_india_avg_precipitation_mm_year.csv"),
}


def fetch_indicator(code: str) -> tuple[dict, list]:
    url = (
        f"https://api.worldbank.org/v2/country/IND/indicator/{code}"
        f"?format=json&per_page=500"
    )
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120, context=ssl_context(True)) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if not isinstance(payload, list) or len(payload) < 2 or payload[1] is None:
        raise RuntimeError(f"no data for indicator {code}: {payload}")
    return payload[0], payload[1]


def save_csv(path, records) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["country_iso3", "country", "indicator_id", "indicator_name", "year", "value"]
        )
        n = 0
        for rec in records:
            writer.writerow(
                [
                    rec.get("countryiso3code") or "IND",
                    (rec.get("country") or {}).get("value"),
                    (rec.get("indicator") or {}).get("id"),
                    (rec.get("indicator") or {}).get("value"),
                    rec.get("date"),
                    rec.get("value"),
                ]
            )
            n += 1
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    for code, (folder, filename) in INDICATORS.items():
        out = RAW_ROOT / folder / filename
        if out.exists() and not args.force:
            log.info("skip existing %s", out)
            continue
        meta, records = fetch_indicator(code)
        n = save_csv(out, records)
        nonzero = sum(1 for r in records if r.get("value") is not None)
        log.info(
            "%s -> %s rows=%s nonzero=%s total_meta=%s",
            code,
            out,
            n,
            nonzero,
            meta.get("total"),
        )


if __name__ == "__main__":
    main()
