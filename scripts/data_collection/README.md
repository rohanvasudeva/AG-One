# Data collection scripts

```bash
py -3 scripts/data_collection/run_all.py
# optional: copy .env.example -> .env and set DATA_GOV_IN_API_KEY / UPAG_*
```

Downloads land in `data/raw/<domain>/`. Cleaning/QC land in `data/processed/`.

| Script | Role |
|--------|------|
| `download_moa_apy.py` | MoA district APY |
| `download_rainfall.py` / `download_rainfall_datagovin.py` | IMD rainfall (+ optional data.gov.in) |
| `download_weather_nasa_power.py` | Capital weather (T/RH/precip/wind) |
| `download_soil.py` | SHC nutrient summaries |
| `download_market_prices.py` / `download_msp.py` | Mandi prices + MSP |
| `download_rbi_fertilizer.py` / `download_owid_fertilizer.py` / `download_worldbank.py` | Fertilizers & WDI |
| `download_ppqs_pesticides.py` | Pesticide Excel |
| `clean_moa_apy.py` | MoA whitespace clean (no imputation) |
| `validate_datasets.py` / `build_inventory.py` | QC + inventory |

Most downloaders accept `--force`. Stdlib only; secrets via `.env`.
