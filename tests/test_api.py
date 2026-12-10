from fastapi.testclient import TestClient
import pandas as pd


def test_forecast_serves_full_historical_window_and_utc_equivalence(tmp_path):
    from gridcast.api import create_app
    from gridcast.data import write_json

    run = tmp_path / "runs" / "test-run"
    run.mkdir(parents=True)
    origin = pd.Timestamp("2025-07-19", tz="UTC")
    targets = pd.date_range("2025-07-19T01:00:00Z", periods=24, freq="h")
    pd.DataFrame({
        "origin_utc": origin, "target_utc": targets, "lead_hour": range(1, 25),
        "actual_mw": 100.0, "point_mw": 102.0, "p10_mw": 95.0, "p50_mw": 101.0, "p90_mw": 110.0,
    }).to_parquet(run / "forecasts.parquet", index=False)
    write_json(run / "metrics.json", {"selected_model": "lightgbm", "source": "EIA", "run_id": "test-run"})
    write_json(tmp_path / "latest.json", {"run_id": "test-run"})
    with TestClient(create_app(tmp_path)) as client:
        forecast = client.get("/forecast", params={"origin_utc": "2025-07-18T20:00:00-04:00"})
        assert forecast.status_code == 200
        assert forecast.json()["selected_model"] == "lightgbm"
        assert len(forecast.json()["hours"]) == 24
        assert forecast.json()["hours"][0]["lead_hour"] == 1
        assert forecast.json()["hours"][23]["lead_hour"] == 24
        assert client.get("/forecast", params={"origin_utc": "2025-07-19"}).status_code == 422
        assert client.get("/forecast", params={"origin_utc": "2025-07-20T00:00Z"}).status_code == 404


def test_missing_artifacts_are_unavailable(tmp_path):
    from gridcast.api import create_app

    client = TestClient(create_app(tmp_path))
    assert client.get("/health").json()["forecast_ready"] is False
    assert client.get("/metrics").status_code == 503
    assert client.get("/dispatch", params={"origin_utc": "2025-07-20T00:00Z"}).status_code == 503
