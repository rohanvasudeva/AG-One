# AG-One Agricultural Data

Indian agricultural datasets for analysis and ML. Layout is **raw** (downloads) and **processed** (cleaned/QC only).

```bash
py -3 scripts/data_collection/run_all.py
```

## Structure

```
data/
├── raw/           # original downloads by domain
│   ├── crop_production/
│   ├── rainfall/
│   ├── weather/
│   ├── soil/
│   ├── fertilizers/
│   ├── pesticides/
│   ├── irrigation/
│   └── market_prices/
└── processed/     # cleaned MoA APY + validation/inventory
```

## What’s in `raw/`

| Domain | Key files | Source | Coverage |
|--------|-----------|--------|----------|
| Crop | `moa_district_apy_1997_2020.csv` | MoA/DES | District APY, 1997–2020 (~329k rows) |
| Rainfall | `imd_subdivision_monthly_rainfall_1901_2015.csv` | IMD / data.gov.in | 36 subdivisions, 1901–2015 |
| Weather | `nasa_power_state_capitals_daily_1997_2024.csv` | NASA POWER | 31 capitals, daily T/RH/precip/wind |
| Soil | `shc_*_summary.csv`, Zenodo zip | MoA SHC (Zenodo aggregate) | District/state NPK, pH, OC |
| Fertilizers | RBI Table 89 CSV; WB/OWID series | RBI ← MoA; WB; FAOSTAT | State NPK; national use |
| Pesticides | PPQS Excel workbooks | PPQS | State demand/consumption |
| Irrigation | World Bank India indicators | World Bank | National % series |
| Markets | Agmarknet monthly/daily; UPAg MSP/WPI; DESAgri MSP PDF | DMI / UPAg / DES | Prices + MSP |

World Bank national CSVs also sit under crop/rainfall/fertilizers/irrigation as small supplements.

## What’s in `processed/`

| File | Purpose |
|------|---------|
| `moa_district_apy_1997_2020_cleaned.csv` | Whitespace-trimmed MoA APY + derived yield check (no imputation) |
| `moa_apy_quality_report.json` | Missing/dupe/yield QC for MoA |
| `dataset_inventory.csv` | File inventory |
| `validation_summary.json` | Parse/size checks |

## Notes

- Official data.gov.in / UPAg live APIs need keys in `.env` (see `.env.example`).
- Soil files are **district/state summaries** (plus one Ahmedpur sample); national point-level SHC bulk is not publicly downloadable here.
- Weather is capital-point reanalysis (NASA POWER), not IMD station series.
- Collectors: `scripts/data_collection/`.
