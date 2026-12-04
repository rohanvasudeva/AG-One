"""Run all automated collectors, cleaners, and validation/inventory builders."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

SCRIPTS = [
    "download_moa_apy.py",
    "download_worldbank.py",
    "download_rainfall.py",
    "download_rainfall_datagovin.py",
    "download_ppqs_pesticides.py",
    "download_msp.py",
    "download_rbi_fertilizer.py",
    "download_owid_fertilizer.py",
    "download_soil.py",
    "download_market_prices.py",
    "download_weather_nasa_power.py",
    "clean_moa_apy.py",
    "validate_datasets.py",
    "build_inventory.py",
]


def main() -> int:
    force = "--force" in sys.argv
    failures = []
    for name in SCRIPTS:
        cmd = [sys.executable, str(HERE / name)]
        if force and name not in {"validate_datasets.py", "build_inventory.py", "clean_moa_apy.py", "download_rainfall_datagovin.py"}:
            cmd.append("--force")
        print("=" * 60)
        print("Running", " ".join(cmd))
        result = subprocess.run(cmd, cwd=str(HERE))
        if result.returncode != 0:
            print(f"FAILED: {name} (exit {result.returncode})")
            failures.append(name)
            # continue with other datasets
    if failures:
        print("Completed with failures:", ", ".join(failures))
        return 1
    print("All collectors finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
