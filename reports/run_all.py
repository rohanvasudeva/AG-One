"""Generate charts + both root PDFs."""

from pathlib import Path
import make_charts
import generate_pdf1
import generate_pdf2

ROOT = Path(__file__).resolve().parents[1]


def main():
    make_charts.main()
    generate_pdf1.build()
    generate_pdf2.build()
    for name in [
        "Crop_Yield_Model_Experiments_and_Results.pdf",
        "Crop_Yield_Project_Explanation_and_Viva_Guide.pdf",
    ]:
        p = ROOT / name
        print("OK" if p.exists() else "MISSING", p, p.stat().st_size if p.exists() else 0)


if __name__ == "__main__":
    main()
