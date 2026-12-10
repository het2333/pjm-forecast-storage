"""FastAPI service for published forecasts and paired replay artifacts."""

from datetime import datetime
import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
import pandas as pd

from .artifacts import load_table, records, resolve_run


def create_app(artifacts_root=None):
    root = Path(artifacts_root or os.environ.get("GRIDCAST_ARTIFACTS", "artifacts"))
    api = FastAPI(title="PJM Load Forecast & Storage Dispatch", version="1.0.0",
                  description="Published UTC day-ahead forecasts and offline replay on public EIA-930 observations.")

    def run():
        try:
            return resolve_run(root)
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise HTTPException(503, "No published experiment. Run the train command first.") from error

    def artifact(name):
        path = run() / name
        if not path.is_file():
            raise HTTPException(503, f"Published artifact {name} is unavailable.")
        return path

    def select_window(name, origin):
        if origin.tzinfo is None or origin.utcoffset() is None:
            raise HTTPException(422, "origin_utc needs a timezone offset.")
        timestamp = pd.Timestamp(origin).tz_convert("UTC")
        table = load_table(artifact(name))
        window = table[table["origin_utc"] == timestamp]
        if window.empty:
            raise HTTPException(404, "No scored historical window at that origin.")
        return timestamp.isoformat(), window

    @api.get("/health")
    def health():
        try:
            current = run()
        except HTTPException:
            return {"status": "ok", "forecast_ready": False, "dispatch_ready": False}
        return {"status": "ok", "forecast_ready": (current / "forecasts.parquet").exists(),
                "dispatch_ready": all((current / name).exists() for name in
                                      ("dispatch_metrics.json", "dispatch_daily.parquet", "dispatch_hourly.parquet")),
                "run_id": current.name}

    @api.get("/metrics")
    def metrics():
        return json.loads(artifact("metrics.json").read_text())

    @api.get("/origins")
    def origins(horizon_hours: int = 24):
        names = {24: "forecasts.parquet", 168: "week_forecasts.parquet"}
        if horizon_hours not in names:
            raise HTTPException(422, "horizon_hours must be 24 or 168.")
        table = load_table(artifact(names[horizon_hours]))
        return {"origin_utc": sorted(timestamp.isoformat() for timestamp in table["origin_utc"].unique())}

    @api.get("/forecast")
    def forecast(origin_utc: datetime):
        origin, window = select_window("forecasts.parquet", origin_utc)
        result = metrics()
        return {
            "origin_utc": origin, "unit": "MW", "horizon_hours": 24, "region": "PJM", "mode": "historical_backtest",
            "selected_model": result["selected_model"], "dataset": result["source"], "run_id": result["run_id"],
            "hours": records(window.sort_values("lead_hour").drop(columns="origin_utc")),
        }

    @api.get("/dispatch/metrics")
    def dispatch_metrics():
        return json.loads(artifact("dispatch_metrics.json").read_text())

    @api.get("/dispatch")
    def dispatch(origin_utc: datetime):
        info = dispatch_metrics()
        origin, hourly = select_window("dispatch_hourly.parquet", origin_utc)
        _, daily = select_window("dispatch_daily.parquet", origin_utc)
        return {
            "origin_utc": origin, "run_id": info["run_id"], "scenario": info["scenario"], "battery": info["battery"],
            "daily": records(daily.drop(columns="origin_utc")),
            "hours": records(hourly.sort_values(["strategy", "target_utc"]).drop(columns="origin_utc")),
        }

    @api.get("/week/metrics")
    def week_metrics():
        return json.loads(artifact("week_metrics.json").read_text())

    @api.get("/week")
    def week(origin_utc: datetime):
        origin, window = select_window("week_forecasts.parquet", origin_utc)
        return {"origin_utc": origin, "unit": "MW", "horizon_hours": 168, "selected_model": "lightgbm_week",
                "hours": records(window.sort_values("lead_hour").drop(columns="origin_utc"))}

    return api


app = create_app()
