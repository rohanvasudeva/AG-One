"""Validate collected raw datasets and write a JSON summary under data/processed/."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from common import PROCESSED_ROOT, PROJECT_ROOT, RAW_ROOT, setup_logging

log = setup_logging("validate")


def validate_csv(path: Path) -> dict:
    info: dict = {
        "file": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "bytes": path.stat().st_size,
        "empty": path.stat().st_size == 0,
    }
    if info["empty"]:
        return info
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        rows = list(csv.reader(f))
    if not rows:
        info["empty"] = True
        return info
    header, data = rows[0], rows[1:]
    info["n_rows"] = len(data)
    info["n_cols"] = len(header)
    info["columns"] = header
    missing = {}
    for i, col in enumerate(header):
        missing[col] = sum(1 for r in data if i >= len(r) or str(r[i]).strip() == "")
    info["missing_nonzero"] = {k: v for k, v in missing.items() if v}
    info["duplicate_rows"] = len(data) - len({tuple(r) for r in data})
    return info


def validate_binary(path: Path, magic: bytes | None = None) -> dict:
    info = {
        "file": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "bytes": path.stat().st_size if path.exists() else 0,
        "exists": path.exists(),
        "empty": (not path.exists()) or path.stat().st_size == 0,
    }
    if path.exists() and magic:
        info["magic_ok"] = path.read_bytes().startswith(magic)
    return info


def main() -> None:
    results = []
    for path in sorted(RAW_ROOT.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() == ".csv":
            results.append(validate_csv(path))
        elif path.suffix.lower() in {".xlsx", ".zip"}:
            results.append(validate_binary(path, b"PK"))
        elif path.suffix.lower() == ".pdf":
            results.append(validate_binary(path, b"%PDF"))
        else:
            results.append(validate_binary(path))

    out = PROCESSED_ROOT / "validation_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    log.info("validated %s files -> %s", len(results), out)
    for item in results:
        status = "EMPTY" if item.get("empty") else "ok"
        extra = ""
        if "n_rows" in item:
            extra = f" rows={item['n_rows']} cols={item['n_cols']}"
        log.info("[%s] %s%s", status, item["file"], extra)


if __name__ == "__main__":
    main()
