"""Read the immutable files behind a published experiment."""

from functools import lru_cache
import json
from pathlib import Path
import re

import pandas as pd


def resolve_run(root):
    root = Path(root)
    latest = json.loads((root / "latest.json").read_text())
    run_id = latest["run_id"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", run_id) or not (root / "runs" / run_id).is_dir():
        raise ValueError("Invalid experiment pointer")
    return root / "runs" / run_id


@lru_cache(maxsize=16)
def _read_parquet(path, mtime_ns):
    return pd.read_parquet(path)


def load_table(path):
    return _read_parquet(path, path.stat().st_mtime_ns)


def records(frame):
    return json.loads(frame.to_json(orient="records", date_format="iso", double_precision=8))
