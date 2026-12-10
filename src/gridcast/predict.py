"""Forecast a new window from frozen models and time-stamped observed history."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .evaluation import ordered_quantiles
from .windows import DELAY, HORIZON, build_windows


def _load_history(path):
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)["load_mw"]
    table = pd.read_csv(path, usecols=["target_utc", "load_mw"])
    timestamps = table["target_utc"]
    if not timestamps.astype(str).str.contains(r"(?:Z|[+-]\d{2}:\d{2})$").all():
        raise ValueError("Supply explicit UTC offsets for every history observation")
    index = pd.DatetimeIndex(pd.to_datetime(timestamps, format="ISO8601", utc=True))
    if index.has_duplicates or index.hasnans or not (index == index.floor("h")).all():
        raise ValueError("History must have unique, aligned hourly timestamps")
    return pd.Series(pd.to_numeric(table["load_mw"], errors="raise").to_numpy(), index=index, name="load_mw")


def predict_new(run, history_path, origin):
    run = Path(run)
    origin = pd.Timestamp(origin)
    if origin.tzinfo is None or origin.tz_convert("UTC") != origin.tz_convert("UTC").normalize():
        raise ValueError("Supply an explicit timezone equivalent to 00:00 UTC")
    origin = origin.tz_convert("UTC")
    cutoff = origin - pd.Timedelta(hours=DELAY)
    history = _load_history(history_path).sort_index().loc[:cutoff]
    if history.empty or history.index[-1] < cutoff - pd.Timedelta(hours=6):
        raise ValueError("No sufficiently recent load history at the forecast cutoff")
    # Fill short trailing outages in exactly the same way as during backtesting.
    history = history.reindex(pd.date_range(history.index[0], cutoff, freq="h"))
    window = build_windows(history, pd.DatetimeIndex([origin]), require_targets=False)
    if window.origins.empty:
        raise ValueError("No complete historical window at this origin")
    frozen = json.loads((run / "frozen.json").read_text())
    model = frozen["selected_model"]
    models = joblib.load(run / "models" / "tree.joblib")
    features = window.tree_features()
    if model == "lightgbm":
        point = models[model].booster_.predict(features)
    elif model == "xgboost":
        point = models[model].predict(features)
    elif model == "persistence":
        point = np.repeat(window.history[0, -1], HORIZON)
    elif model in ("seasonal_48h", "seasonal_168h"):
        point = window.seasonal(int(model.removeprefix("seasonal_").removesuffix("h")))[0]
    else:
        import torch

        from .neural import NETWORKS, Scale, predict_neural

        torch.set_num_threads(1)
        state = torch.load(run / "models" / f"{model}.pt", map_location="cpu", weights_only=True)
        net = NETWORKS[model]()
        net.load_state_dict(state["state_dict"])
        point = predict_neural(net, window, Scale(state["mean"], state["std"]))[0]
    raw_bands = np.column_stack([q.booster_.predict(features) for q in models["quantiles"]])
    bands = ordered_quantiles(raw_bands)
    radius = np.array(frozen["quantile_calibration_mw_by_hour"])
    bands[:, 0] = np.maximum(0, bands[:, 0] - radius)
    bands[:, 2] += radius
    return {
        "run_id": frozen["run_id"], "origin_utc": origin.isoformat(), "available_through_utc": cutoff.isoformat(),
        "selected_model": model, "unit": "MW", "mode": "prospective",
        "hours": [
            {"target_utc": (origin + pd.Timedelta(hours=h)).isoformat(), "lead_hour": h,
             "point_mw": float(max(point[h - 1], 0)), "p10_mw": float(bands[h - 1, 0]),
             "p50_mw": float(bands[h - 1, 1]), "p90_mw": float(bands[h - 1, 2])}
            for h in range(1, HORIZON + 1)
        ],
    }
