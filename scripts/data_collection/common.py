"""Shared helpers for AG-One data collection scripts."""

from __future__ import annotations

import json
import logging
import os
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = Path(os.environ.get("AG_ONE_DATA_RAW", PROJECT_ROOT / "data" / "raw"))
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"

USER_AGENT = "AG-One-DataCollector/1.0 (+local research; contact via project README)"


def setup_logging(name: str) -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    return logging.getLogger(name)


def load_dotenv(path: Path | None = None) -> None:
    """Minimal .env loader (no external dependency)."""
    env_path = path or (PROJECT_ROOT / ".env")
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        os.environ.setdefault(key, value)


def ssl_context(verify: bool = True) -> ssl.SSLContext:
    if verify:
        return ssl.create_default_context()
    return ssl._create_unverified_context()


def download(
    url: str,
    dest: Path,
    *,
    timeout: int = 180,
    verify_ssl: bool = True,
    skip_if_exists: bool = True,
    min_bytes: int = 1,
    expected_magic: bytes | None = None,
    retries: int = 3,
    sleep_s: float = 2.0,
) -> Path:
    """Download a URL to dest. Skips when a non-empty file already exists."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if skip_if_exists and dest.exists() and dest.stat().st_size >= min_bytes:
        logging.getLogger("download").info("skip existing %s (%s bytes)", dest, dest.stat().st_size)
        return dest

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout, context=ssl_context(verify_ssl)) as resp:
                data = resp.read()
            if len(data) < min_bytes:
                raise RuntimeError(f"downloaded payload too small ({len(data)} bytes)")
            if expected_magic and not data.startswith(expected_magic):
                raise RuntimeError(
                    f"unexpected file signature {data[:8]!r}; expected prefix {expected_magic!r}"
                )
            dest.write_bytes(data)
            logging.getLogger("download").info("saved %s (%s bytes) from %s", dest, len(data), url)
            return dest
        except Exception as exc:  # noqa: BLE001 - collect and retry
            last_err = exc
            logging.getLogger("download").warning(
                "attempt %s/%s failed for %s: %s", attempt, retries, url, exc
            )
            time.sleep(sleep_s * attempt)
    raise RuntimeError(f"failed to download {url}") from last_err


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name, default)
    return value if value not in (None, "") else None
