"""Extract RBI Handbook Table 89: State-wise Fertiliser (N,P&K) consumption.

Official page: https://www.rbi.org.in/Scripts/PublicationsView.aspx?id=23538
Underlying source cited by RBI: Agricultural Statistics at a Glance (MoA&FW).

The linked .XLSX on rbidocs.rbi.org.in often returns an HTML interstitial when
fetched programmatically; this script therefore parses the HTML table published
on the RBI page and stores a CSV + provenance note.
"""

from __future__ import annotations

import argparse
import csv
import re
import urllib.request
from html import unescape

from common import RAW_ROOT, USER_AGENT, download, setup_logging, ssl_context

log = setup_logging("rbi_fertilizer")
OUT_DIR = RAW_ROOT / "fertilizers"
PAGE_URL = "https://www.rbi.org.in/Scripts/PublicationsView.aspx?id=23538"
XLSX_URL = (
    "https://rbidocs.rbi.org.in/rdocs/Publications/DOCs/"
    "89T_11122025CC34A78CE2D64C1D880A9B4B6FA1135D.XLSX"
)


def fetch_html(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120, context=ssl_context(True)) as resp:
        return resp.read().decode("utf-8", errors="replace")


def parse_table(html: str) -> list[list[str]]:
    match = re.search(r"<table[\s\S]*?Andhra Pradesh[\s\S]*?</table>", html, re.I)
    if not match:
        raise RuntimeError("could not locate fertiliser consumption table on RBI page")
    table = match.group(0)
    parsed: list[list[str]] = []
    for row in re.findall(r"<tr[\s\S]*?</tr>", table, re.I):
        cells = re.findall(r"<t[hd][^>]*>([\s\S]*?)</t[hd]>", row, re.I)
        clean = []
        for cell in cells:
            text = unescape(re.sub(r"<[^>]+>", "", cell))
            text = " ".join(text.replace("\xa0", " ").split())
            clean.append(text)
        if any(clean):
            parsed.append(clean)
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    html = fetch_html(PAGE_URL)
    rows = parse_table(html)
    # Prefer the real header row (state + fiscal-year columns), not the title
    # line that also contains the substring "State" (e.g. "State-wise ...").
    hdr_i = next(
        i
        for i, r in enumerate(rows)
        if r
        and len(r) >= 5
        and "state" in r[0].lower()
        and any(re.search(r"\d{4}", c or "") for c in r[1:])
    )
    header = rows[hdr_i]
    data = rows[hdr_i + 1 :]
    # Drop trailing footnote-only / single-cell rows
    data = [r for r in data if len(r) >= 2]
    ncols = len(header)
    if ncols < 5:
        raise RuntimeError(f"unexpected RBI header width: {header!r}")
    norm = []
    for r in data:
        if len(r) < ncols:
            r = r + [""] * (ncols - len(r))
        elif len(r) > ncols:
            r = r[:ncols]
        norm.append(r)

    csv_path = OUT_DIR / "rbi_table89_statewise_fertiliser_consumption_npk.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(norm)

    log.info("wrote %s (%s data rows); units=thousand tonnes; source=%s", csv_path, len(norm), PAGE_URL)

    # Attempt native XLSX; do not keep HTML masquerading as XLSX
    xlsx_path = OUT_DIR / "rbi_table89_statewise_fertiliser_consumption_npk.xlsx"
    try:
        download(
            XLSX_URL,
            xlsx_path,
            skip_if_exists=False,
            expected_magic=b"PK",
            retries=1,
        )
    except Exception as exc:  # noqa: BLE001
        if xlsx_path.exists():
            xlsx_path.unlink()
        log.warning("native XLSX unavailable via script (%s); CSV extract retained", exc)


if __name__ == "__main__":
    main()
