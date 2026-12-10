"""Ingest the published EIA-930 balance CSVs and audit PJM measurements."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.request import Request, urlopen

import pandas as pd


SOURCE = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/"
AUTHORITY = "Balancing Authority"
UTC_END = "UTC Time at End of Hour"
DEMAND = "Demand (MW)"
FILES = tuple(
    f"EIA930_BALANCE_{year}_{half}.csv"
    for year in range(2022, 2026)
    for half in ("Jan_Jun", "Jul_Dec")
)


@contextmanager
def atomic_file(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as handle:
        temp = Path(handle.name)
    try:
        yield temp
        temp.chmod(0o644)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, payload):
    with atomic_file(path) as temp:
        temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def sha256(path):
    with Path(path).open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def read_balance_file(path):
    frame = pd.read_csv(path, usecols=[AUTHORITY, UTC_END, DEMAND])
    pjm = frame.loc[frame[AUTHORITY].eq("PJM")]
    if pjm.empty:
        raise ValueError(f"No PJM rows in {path}")
    index = pd.DatetimeIndex(
        pd.to_datetime(pjm[UTC_END], format="%m/%d/%Y %I:%M:%S %p", utc=True),
        name="target_utc",
    )
    if index.hasnans or not (index == index.floor("h")).all():
        raise ValueError(f"Invalid hourly UTC timestamp in {path}")
    if index.has_duplicates:
        raise ValueError(f"Found duplicate PJM UTC timestamps in {path}")
    values = pd.to_numeric(pjm[DEMAND], errors="raise").to_numpy(dtype=float)
    return pd.Series(values, index=index, name="load_mw").sort_index()


def _acquire(root, name, refresh):
    path = root / "raw" / name
    url = SOURCE + name
    if not path.exists() or refresh:
        for retry in range(4):
            try:
                with atomic_file(path) as temp:
                    request = Request(url, headers={"User-Agent": "pjm-forecast-storage/1.0"})
                    with urlopen(request, timeout=45) as response, temp.open("wb") as file:
                        shutil.copyfileobj(response, file)
                    series = read_balance_file(temp)
                break
            except (OSError, ValueError):
                if retry == 3:
                    raise
                sleep(2 ** retry)
    else:
        series = read_balance_file(path)
    detail = {
        "name": name,
        "url": url,
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
        "file_mtime_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
        "pjm_rows": len(series),
        "null_demand": int(series.isna().sum()),
        "first_utc": series.index[0].isoformat(),
        "last_utc": series.index[-1].isoformat(),
    }
    print(f"{name} — {len(series):,} PJM hours", flush=True)
    return series, detail


def prepare_data(root, refresh=False):
    root = Path(root)
    with ThreadPoolExecutor(max_workers=4) as pool:
        loaded = list(pool.map(lambda name: _acquire(root, name, refresh), FILES))
    raw = pd.concat([series for series, _ in loaded], verify_integrity=True).sort_index()
    clean = raw.asfreq("h")
    manifest = {
        "source": "U.S. EIA-930 Hourly Electric Grid Monitor",
        "balancing_authority": "PJM",
        "target": DEMAND,
        "timezone": "UTC",
        "raw_rows": len(raw),
        "missing_timestamps": len(clean) - len(raw),
        "missing_load_after_reindexing": int(clean.isna().sum()),
        "files": [detail for _, detail in loaded],
    }
    path = root / "pjm_hourly.parquet"
    with atomic_file(path) as temp:
        clean.to_frame().to_parquet(temp)
    manifest["processed_sha256"] = sha256(path)
    write_json(root / "manifest.json", manifest)
    return manifest
