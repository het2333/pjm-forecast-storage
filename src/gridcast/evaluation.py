"""Score forecasting models and intervals on identical observations."""

import numpy as np
import pandas as pd

from .windows import ET


QUANTILES = np.array([0.1, 0.5, 0.9])


def point_metrics(actual, prediction):
    error = np.asarray(prediction) - actual
    absolute = np.abs(error)
    return {
        "mae_mw": float(absolute.mean()),
        "rmse_mw": float(np.sqrt(np.mean(error ** 2))),
        "wape_pct": float(100 * absolute.sum() / np.abs(actual).sum()),
    }


def choose_model(actual, predictions):
    if not predictions:
        raise ValueError("No candidate forecasts")
    return min(predictions, key=lambda key: point_metrics(actual, predictions[key])["wape_pct"])


def ordered_quantiles(prediction):
    return np.sort(np.maximum(prediction, 0), axis=-1)


def quantile_metrics(actual, bands):
    error = actual[..., None] - bands
    losses = np.maximum(QUANTILES * error, (QUANTILES - 1) * error)
    lower, upper = bands[..., 0], bands[..., 2]
    return {
        "pinball_mw": {"p10": float(losses[..., 0].mean()), "p50": float(losses[..., 1].mean()),
                       "p90": float(losses[..., 2].mean())},
        "coverage_pct": float(100 * np.mean((actual >= lower) & (actual <= upper))),
        "mean_width_mw": float(np.mean(upper - lower)),
    }


def forecast_breakdown(origins, actual, predictions):
    offsets = pd.to_timedelta(np.tile(np.arange(actual.shape[1]), len(origins)), unit="h")
    local = (origins.repeat(actual.shape[1]) + offsets).tz_convert(ET)
    names = np.array(["DJF", "MAM", "JJA", "SON"])
    seasons = names[(local.month % 12 // 3).to_numpy()]
    stats = {}
    for name, estimate in predictions.items():
        absolute = np.abs(actual - estimate)
        flat_estimate = estimate.ravel()
        stats[name] = {
            **point_metrics(actual, estimate),
            "lead_mae_mw": absolute.mean(axis=0).tolist(),
            "seasonal_wape_pct": {
                season: point_metrics(actual.ravel()[seasons == season], flat_estimate[seasons == season])["wape_pct"]
                for season in names if np.any(seasons == season)
            },
            "peak_mae_mw": float(np.abs(actual.max(axis=1) - estimate.max(axis=1)).mean()),
            "peak_hour_mae": float(np.abs(actual.argmax(axis=1) - estimate.argmax(axis=1)).mean()),
        }
    return stats


def monitor_errors(validation, validation_forecast, test, test_forecast):
    def daily_wape(observed, predicted):
        return 100 * np.abs(observed - predicted).sum(axis=1) / np.abs(observed).sum(axis=1)

    reference = daily_wape(validation.targets, validation_forecast)
    test_series = pd.Series(daily_wape(test.targets, test_forecast), index=test.origins)
    threshold = float(np.quantile(reference, 0.95))
    month_rows = [
        {"month": date.strftime("%Y-%m"), "mean_daily_wape_pct": float(group.mean()),
         "above_validation_p95_days": int((group > threshold).sum()), "days": len(group)}
        for date, group in test_series.resample("MS") if len(group)
    ]
    return {"validation_daily_p95_wape_pct": threshold, "monthly": month_rows}
