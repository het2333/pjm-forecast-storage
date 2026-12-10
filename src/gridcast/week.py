"""Independent 168-hour direct forecasting extension with nonoverlapping scored weeks."""

import json
from pathlib import Path

import joblib
from lightgbm import LGBMRegressor, early_stopping
import numpy as np
import pandas as pd

from .data import atomic_file, sha256, write_json
from .evaluation import point_metrics
from .windows import DELAY, SPLITS, calendar_features


WEEK = 24 * 7
OFFSETS = pd.to_timedelta(np.arange(1, WEEK + 1), unit="h")


def week_reference_times(origin):
    targets = origin + OFFSETS
    previous = targets - pd.Timedelta(hours=WEEK)
    too_recent = previous > origin - pd.Timedelta(hours=DELAY)
    return previous - pd.to_timedelta(np.where(too_recent, WEEK, 0), unit="h")


def _week_input(raw, split, daily):
    raw = raw.asfreq("h")
    filled = raw.ffill(limit=6)
    start, end = map(lambda s: pd.Timestamp(s, tz="UTC"), SPLITS[split])
    last_origin = end - pd.Timedelta(hours=WEEK + (0 if split == "test" else DELAY))
    origins = pd.date_range(start, last_origin, freq="D" if daily else "W-MON")
    kept, features, labels, baseline = [], [], [], []
    for origin in origins:
        target_utc = origin + OFFSETS
        values = raw.reindex(target_utc).to_numpy()
        history = filled.loc[:origin - pd.Timedelta(hours=DELAY)].tail(336).to_numpy()
        last_week = filled.reindex(week_reference_times(origin)).to_numpy()
        if (len(history) < 336 or not np.isfinite(history).all()
                or not np.isfinite(values).all() or not np.isfinite(last_week).all()):
            continue
        lead = np.arange(1, WEEK + 1)
        reference_two_weeks = history[lead + DELAY - 1]
        summary = np.stack((history[-1], history[-24:].mean(), history[-168:].mean(), history.mean()))
        features.append(np.column_stack((
            calendar_features(target_utc), lead, last_week, reference_two_weeks,
            np.broadcast_to(summary, (WEEK, len(summary))),
        )))
        kept.append(origin)
        labels.append(values)
        baseline.append(last_week)
    if not kept:
        raise ValueError(f"No complete 168-hour {split} windows")
    return pd.DatetimeIndex(kept), np.concatenate(features), np.array(labels), np.array(baseline)


def run_week(data_root, run):
    data_root, run = Path(data_root), Path(run)
    manifest = json.loads((run / "frozen.json").read_text())
    path = data_root / "pjm_hourly.parquet"
    if sha256(path) != manifest["data_manifest"]["processed_sha256"]:
        raise ValueError("The 168-hour extension needs the same frozen EIA snapshot")
    raw = pd.read_parquet(path)["load_mw"]
    train, validation = _week_input(raw, "train", daily=True), _week_input(raw, "validation", daily=False)
    model = LGBMRegressor(
        objective="regression_l1", metric="l1", n_estimators=500, learning_rate=0.045,
        num_leaves=31, min_child_samples=50, subsample=0.9, subsample_freq=1, colsample_bytree=0.9,
        n_jobs=manifest["experiment"]["threads"], verbosity=-1, random_state=manifest["experiment"]["seed"],
    )
    model.fit(train[1], train[2].ravel(), eval_set=[(validation[1], validation[2].ravel())],
              callbacks=[early_stopping(30, verbose=False)])
    origins, features, actual, baseline = _week_input(raw, "test", daily=False)
    point = np.maximum(0, model.booster_.predict(features).reshape(actual.shape))
    targets = origins.repeat(WEEK) + pd.to_timedelta(np.tile(np.arange(1, WEEK + 1), len(origins)), unit="h")
    table = pd.DataFrame({
        "origin_utc": origins.repeat(WEEK), "target_utc": targets, "lead_hour": np.tile(np.arange(1, WEEK + 1), len(origins)),
        "actual_mw": actual.ravel(), "point_mw": point.ravel(), "seasonal_reference_mw": baseline.ravel(),
    })
    with atomic_file(run / "week_forecasts.parquet") as temp:
        table.to_parquet(temp, index=False)
    joblib.dump(model, run / "models" / "lightgbm_week.joblib")
    stats = {
        "horizon_hours": WEEK, "test_windows": len(origins), "train_windows": len(train[0]),
        "validation_windows": len(validation[0]), "first_test_origin": origins[0].isoformat(),
        "selection": "Fixed LightGBM specification; early stopping on 2024 nonoverlapping Mondays",
        "lightgbm": point_metrics(actual, point), "seasonal": point_metrics(actual, baseline),
        "wape_by_day_pct": [
            point_metrics(actual[:, day * 24:(day + 1) * 24], point[:, day * 24:(day + 1) * 24])["wape_pct"]
            for day in range(7)
        ],
    }
    write_json(run / "week_metrics.json", stats)
    print(f"{len(origins)} paired test weeks — 168h WAPE {stats['lightgbm']['wape_pct']:.3f}%", flush=True)
    return stats
