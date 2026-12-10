"""Train, select on validation, then replay a frozen configuration in 2025."""

from datetime import datetime, timezone
from hashlib import sha256 as hash_sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from uuid import uuid4

import joblib
from lightgbm import LGBMRegressor, early_stopping
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from .data import atomic_file, sha256, write_json
from .evaluation import (
    QUANTILES, choose_model, forecast_breakdown, monitor_errors, ordered_quantiles,
    point_metrics, quantile_metrics,
)
from .windows import (
    CALENDAR_NAMES, CALIBRATION_START, DELAY, HISTORY, TREE_NAMES, build_windows, daily_origins, tuning_origins,
)


SEASONAL = ("seasonal_48h", "seasonal_168h")


def _baselines(windows):
    return {
        "persistence": np.repeat(windows.history[:, -1:], windows.horizon, axis=1),
        "seasonal_48h": windows.seasonal(48),
        "seasonal_168h": windows.seasonal(168),
    }


def _train_lgb(train, validation, cfg, calendar=True, alpha=None):
    names = TREE_NAMES if calendar else TREE_NAMES[:-len(CALENDAR_NAMES)]
    kwargs = {"objective": "regression_l1", "metric": "l1"}
    rounds = cfg["tree_rounds"]
    if alpha is not None:
        kwargs = {"objective": "quantile", "metric": "quantile", "alpha": alpha}
        rounds = cfg["quantile_rounds"]
    model = LGBMRegressor(
        **kwargs, n_estimators=rounds, learning_rate=0.045, num_leaves=31,
        min_child_samples=35, subsample=0.9, subsample_freq=1, colsample_bytree=0.9,
        verbosity=-1, random_state=cfg["seed"], n_jobs=cfg["threads"],
    )
    model.fit(train.tree_features(calendar), train.targets.ravel(), feature_name=list(names),
              eval_set=[(validation.tree_features(calendar), validation.targets.ravel())],
              callbacks=[early_stopping(30, verbose=False)])
    return model


def _tree_predict(model, windows, calendar=True):
    features = windows.tree_features(calendar)
    prediction = model.booster_.predict(features) if isinstance(model, LGBMRegressor) else model.predict(features)
    return np.maximum(prediction.reshape(windows.targets.shape), 0)


def _raw_bands(models, windows):
    return ordered_quantiles(np.stack([_tree_predict(model, windows) for model in models], axis=-1))


def _apply_calibration(bands, radius):
    result = bands.copy()
    result[..., 0] = np.maximum(0, result[..., 0] - radius)
    result[..., 2] += radius
    return result


def _quantile_radius(raw, observed, mask):
    errors = np.maximum(raw[..., 0] - observed, observed - raw[..., 2])[mask]
    # Per-hour marginal widening, using only second-half 2024 labels.
    k = min(len(errors), int(np.ceil((len(errors) + 1) * 0.8)))
    return np.maximum(0, np.sort(errors, axis=0)[k - 1])


def _new_run(root):
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{timestamp}-{uuid4().hex[:8]}"
    run = Path(root) / "runs" / run_id
    run.mkdir(parents=True)
    return run_id, run


def _code_fingerprint():
    source_dir = Path(__file__).parent
    files = [(f"src/gridcast/{path.name}", path) for path in sorted(source_dir.glob("*.py"))]
    project_dir = source_dir.parent.parent
    files.extend((name, project_dir / name) for name in ("pyproject.toml", "uv.lock") if (project_dir / name).is_file())
    inventory = {name: sha256(path) for name, path in files}
    return {"sha256": hash_sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest(), "files": inventory}


def run_experiment(data_root, artifacts_root, experiment_config, battery_config, tracking=False):
    data_root, artifacts_root = Path(data_root), Path(artifacts_root)
    cfg = json.loads(Path(experiment_config).read_text())
    battery = json.loads(Path(battery_config).read_text())
    source = json.loads((data_root / "manifest.json").read_text())
    series_path = data_root / "pjm_hourly.parquet"
    if sha256(series_path) != source["processed_sha256"]:
        raise ValueError("Processed data and manifest disagree. Refresh the data step.")
    raw = pd.read_parquet(series_path)["load_mw"]
    train = build_windows(raw, daily_origins("train"))
    validation = build_windows(raw, daily_origins("validation"))
    tune = build_windows(raw, tuning_origins())
    if min(len(train.origins), len(tune.origins), len(validation.origins)) == 0:
        raise ValueError("No valid training or validation windows")
    run_id, run = _new_run(artifacts_root)
    print(f"{run_id} — train {len(train.origins)}, validation {len(validation.origins)} UTC days", flush=True)
    model_dir = run / "models"
    model_dir.mkdir()
    timings = {}
    started = time.perf_counter()
    lgb = _train_lgb(train, tune, cfg)
    timings["lightgbm"] = time.perf_counter() - started
    started = time.perf_counter()
    xgb = XGBRegressor(
        objective="reg:absoluteerror", n_estimators=cfg["tree_rounds"], max_depth=5,
        learning_rate=0.045, subsample=0.9, colsample_bytree=0.9,
        tree_method="hist", random_state=cfg["seed"], n_jobs=cfg["threads"],
        early_stopping_rounds=30,
    )
    xgb.fit(train.tree_features(), train.targets.ravel(),
            eval_set=[(tune.tree_features(), tune.targets.ravel())], verbose=False)
    timings["xgboost"] = time.perf_counter() - started
    lgb_no_calendar = _train_lgb(train, tune, cfg, calendar=False)
    quantile_models = [_train_lgb(train, tune, cfg, alpha=float(q)) for q in QUANTILES]
    joblib.dump({"lightgbm": lgb, "xgboost": xgb, "quantiles": quantile_models}, model_dir / "tree.joblib")

    write_json(run / "experiment_config.json", cfg)
    snapshot = run / "input_snapshot.parquet"
    shutil.copyfile(series_path, snapshot)
    if sha256(snapshot) != source["processed_sha256"]:
        raise ValueError("The source changed during experiment setup")
    worker = [sys.executable, "-m", "gridcast.neural"]

    def estimate(windows, split_name):
        subprocess.run([*worker, split_name, str(snapshot), str(run)], check=True, timeout=1200)
        with np.load(run / f"neural_{split_name}.npz") as neural_forecasts:
            predictions = dict(neural_forecasts.items())
        return {
            **_baselines(windows), "lightgbm": _tree_predict(lgb, windows),
            "xgboost": _tree_predict(xgb, windows), **predictions,
        }

    validation_forecasts = estimate(validation, "validation")
    neural_training = json.loads((run / "neural_training.json").read_text())
    timings.update(neural_training["timings"])
    selected = choose_model(validation.targets, validation_forecasts)
    seasonal = choose_model(validation.targets, {name: validation_forecasts[name] for name in SEASONAL})
    val_bands = _raw_bands(quantile_models, validation)
    calibration_days = validation.origins >= CALIBRATION_START
    radius = (
        _quantile_radius(val_bands, validation.targets, calibration_days)
        if cfg["interval_calibration"] and calibration_days.any() else np.zeros(validation.horizon)
    )
    manifest = {
        "run_id": run_id, "data_manifest": source, "experiment": cfg, "battery": battery,
        "code_fingerprint": _code_fingerprint(),
        "selection_measure": "2024 validation WAPE", "selected_model": selected,
        "seasonal_model": seasonal, "quantile_calibration_mw_by_hour": radius.tolist(),
        "load_reference_mw": float(np.quantile(train.targets, 0.95)),
        "availability_delay_hours": DELAY, "history_hours": HISTORY,
        "label_availability_rule": "Fitting and selection labels end no later than the next phase start minus 2h",
    }
    write_json(run / "frozen.json", manifest)
    print(f"Selection frozen before test — {selected}, seasonal reference {seasonal}", flush=True)

    test = build_windows(raw, daily_origins("test"))
    if len(test.origins) == 0:
        raise ValueError("No common 2025 scoring windows")
    started = time.perf_counter()
    forecasts = estimate(test, "test")
    test_inference_s = time.perf_counter() - started
    bands = _apply_calibration(_raw_bands(quantile_models, test), radius)
    lead = np.arange(1, test.horizon + 1)
    index = test.origins.repeat(test.horizon)
    frame = pd.DataFrame({
        "origin_utc": index,
        "target_utc": index + pd.to_timedelta(np.tile(lead, len(test.origins)), unit="h"),
        "lead_hour": np.tile(lead, len(test.origins)),
        "actual_mw": test.targets.ravel(),
        "point_mw": forecasts[selected].ravel(),
        "p10_mw": bands[..., 0].ravel(),
        "p50_mw": bands[..., 1].ravel(),
        "p90_mw": bands[..., 2].ravel(),
        **{name: values.ravel() for name, values in forecasts.items()},
    })
    with atomic_file(run / "forecasts.parquet") as temp:
        frame.to_parquet(temp, index=False)

    shap_rows = np.linspace(0, len(frame) - 1, min(len(frame), 512), dtype=int)
    shap = lgb.booster_.predict(test.tree_features()[shap_rows], pred_contrib=True)[:, :-1]
    feature_contributions = sorted(
        ({"feature": name, "mean_abs_shap_mw": float(value)}
         for name, value in zip(TREE_NAMES, np.abs(shap).mean(axis=0))),
        key=lambda row: -row["mean_abs_shap_mw"],
    )
    metrics = {
        "run_id": run_id, "source": source["source"], "region": "PJM", "selection_measure": manifest["selection_measure"],
        "selected_model": selected, "seasonal_model": seasonal,
        "splits": {
            label: {"windows": len(windows.origins), "omissions": windows.omissions}
            for label, windows in (("train", train), ("validation", validation), ("test", test))
        },
        "validation": forecast_breakdown(validation.origins, validation.targets, validation_forecasts),
        "test": forecast_breakdown(test.origins, test.targets, forecasts),
        "quantile": quantile_metrics(test.targets, bands),
        "uncalibrated_quantile": quantile_metrics(test.targets, _raw_bands(quantile_models, test)),
        "calendar_ablation": {
            "lightgbm_with_calendar": point_metrics(test.targets, forecasts["lightgbm"]),
            "lightgbm_load_only": point_metrics(test.targets, _tree_predict(lgb_no_calendar, test, False)),
        },
        "drift": monitor_errors(validation, validation_forecasts[selected], test, forecasts[selected]),
        "tree_shap": feature_contributions,
        "neural_training": neural_training["curves"],
        "train_elapsed_s": timings,
        "test_inference_elapsed_s_all_point_models": test_inference_s,
        "test_inference_scope": "Point models on CPU, includes process startup and feature construction",
    }
    write_json(run / "metrics.json", metrics)
    if tracking:
        _log_tracking(artifacts_root, run, metrics, cfg)
    write_json(artifacts_root / "latest.json", {"run_id": run_id})
    print(f"Scored {len(test.origins)} test days — {selected} WAPE {metrics['test'][selected]['wape_pct']:.3f}%", flush=True)
    return run


def _log_tracking(artifacts_root, run, metrics, cfg):
    import mlflow

    mlflow.set_tracking_uri((artifacts_root / "mlruns").resolve().as_uri())
    mlflow.set_experiment("EIA-930 PJM 24h forecasting")
    with mlflow.start_run(run_name=run.name):
        mlflow.log_params({"seed": cfg["seed"], "tree_rounds": cfg["tree_rounds"],
                           "neural_epochs": cfg["neural_epochs"], "selection": metrics["selected_model"]})
        for name, scores in metrics["test"].items():
            mlflow.log_metric(f"test_wape_pct.{name}", scores["wape_pct"])
        mlflow.log_metric("test_interval_coverage_pct", metrics["quantile"]["coverage_pct"])
        for name in ("metrics.json", "frozen.json"):
            mlflow.log_artifact(str(run / name))
