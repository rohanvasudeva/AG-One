"""Download NASA POWER daily ag-meteorology for Indian state capitals.

Source: https://power.larc.nasa.gov/
API: /api/temporal/daily/point
No API key required.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.parse
import urllib.request

from common import RAW_ROOT, USER_AGENT, setup_logging, ssl_context

log = setup_logging("nasa_power")

# Approximate state/UT capital coordinates for alignment with state-level agri data
LOCATIONS = [
    ("Andhra Pradesh", "Amaravati", 16.541, 80.515),
    ("Arunachal Pradesh", "Itanagar", 27.084, 93.605),
    ("Assam", "Dispur", 26.141, 91.791),
    ("Bihar", "Patna", 25.595, 85.137),
    ("Chhattisgarh", "Raipur", 21.251, 81.629),
    ("Delhi", "New Delhi", 28.614, 77.209),
    ("Goa", "Panaji", 15.491, 73.827),
    ("Gujarat", "Gandhinagar", 23.215, 72.636),
    ("Haryana", "Chandigarh", 30.733, 76.779),
    ("Himachal Pradesh", "Shimla", 31.104, 77.173),
    ("Jammu and Kashmir", "Srinagar", 34.083, 74.797),
    ("Jharkhand", "Ranchi", 23.344, 85.309),
    ("Karnataka", "Bengaluru", 12.972, 77.595),
    ("Kerala", "Thiruvananthapuram", 8.524, 76.937),
    ("Madhya Pradesh", "Bhopal", 23.260, 77.413),
    ("Maharashtra", "Mumbai", 19.076, 72.877),
    ("Manipur", "Imphal", 24.817, 93.936),
    ("Meghalaya", "Shillong", 25.578, 91.893),
    ("Mizoram", "Aizawl", 23.727, 92.718),
    ("Nagaland", "Kohima", 25.675, 94.109),
    ("Odisha", "Bhubaneswar", 20.296, 85.825),
    ("Puducherry", "Puducherry", 11.941, 79.808),
    ("Punjab", "Chandigarh", 30.733, 76.779),
    ("Rajasthan", "Jaipur", 26.912, 75.787),
    ("Sikkim", "Gangtok", 27.339, 88.607),
    ("Tamil Nadu", "Chennai", 13.083, 80.270),
    ("Telangana", "Hyderabad", 17.385, 78.487),
    ("Tripura", "Agartala", 23.831, 91.287),
    ("Uttar Pradesh", "Lucknow", 26.847, 80.947),
    ("Uttarakhand", "Dehradun", 30.317, 78.032),
    ("West Bengal", "Kolkata", 22.573, 88.364),
]

PARAMS = "T2M_MAX,T2M_MIN,T2M,RH2M,PRECTOTCORR,WS2M"
OUT = RAW_ROOT / "weather" / "nasa_power_state_capitals_daily_1997_2024.csv"


def fetch(lat: float, lon: float, start: str, end: str) -> dict:
    q = {
        "parameters": PARAMS,
        "community": "AG",
        "longitude": lon,
        "latitude": lat,
        "start": start,
        "end": end,
        "format": "JSON",
    }
    url = "https://power.larc.nasa.gov/api/temporal/daily/point?" + urllib.parse.urlencode(q)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=180, context=ssl_context(True)) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="19970101")
    parser.add_argument("--end", default="20241231")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--sleep", type=float, default=1.5)
    args = parser.parse_args()

    if OUT.exists() and not args.force and OUT.stat().st_size > 1_000_000:
        log.info("skip existing %s", OUT)
        return

    fieldnames = [
        "state",
        "location_name",
        "latitude",
        "longitude",
        "date",
        "t2m_max_c",
        "t2m_min_c",
        "t2m_c",
        "rh2m_pct",
        "precipitation_mm",
        "ws2m_m_s",
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for state, name, lat, lon in LOCATIONS:
            log.info("NASA POWER %s / %s", state, name)
            try:
                payload = fetch(lat, lon, args.start, args.end)
            except Exception as exc:  # noqa: BLE001
                log.error("failed %s: %s", state, exc)
                time.sleep(args.sleep * 2)
                continue
            params = ((payload.get("properties") or {}).get("parameter")) or {}
            dates = sorted(params.get("T2M", {}).keys()) if params.get("T2M") else []
            for d in dates:
                writer.writerow(
                    {
                        "state": state,
                        "location_name": name,
                        "latitude": lat,
                        "longitude": lon,
                        "date": f"{d[0:4]}-{d[4:6]}-{d[6:8]}",
                        "t2m_max_c": params.get("T2M_MAX", {}).get(d),
                        "t2m_min_c": params.get("T2M_MIN", {}).get(d),
                        "t2m_c": params.get("T2M", {}).get(d),
                        "rh2m_pct": params.get("RH2M", {}).get(d),
                        "precipitation_mm": params.get("PRECTOTCORR", {}).get(d),
                        "ws2m_m_s": params.get("WS2M", {}).get(d),
                    }
                )
                rows_written += 1
            time.sleep(args.sleep)

    log.info("wrote %s rows -> %s", rows_written, OUT)


if __name__ == "__main__":
    main()
