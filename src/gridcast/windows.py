"""Construct day-ahead windows with an explicit availability cutoff."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar


HORIZON = 24
HISTORY = 168
DELAY = 2
CALIBRATION_START = pd.Timestamp("2024-07-01", tz="UTC")
ET = "America/New_York"
SPLITS = {
    "train": ("2022-01-02", "2024-01-01"),
    "validation": ("2024-01-01", "2025-01-01"),
    "test": ("2025-01-01", "2026-01-01"),
}
CALENDAR_NAMES = (
    "local_hour_sin", "local_hour_cos", "weekday_sin", "weekday_cos",
    "day_of_year_sin", "day_of_year_cos", "is_weekend", "is_federal_holiday",
)
LAGS = (0, 1, 2, 5, 11, 23, 47, 71, 119, 167)
TREE_NAMES = (
    *(f"cutoff_lag_{h}h" for h in LAGS),
    "last_6h_mean", "last_24h_mean", "last_168h_mean", "last_24h_range",
    "history_missing_fraction", "seasonal_48h", "seasonal_168h", "lead_hour",
    *CALENDAR_NAMES,
)


@dataclass(frozen=True)
class Windows:
    origins: pd.DatetimeIndex
    history: np.ndarray
    missing: np.ndarray
    calendar: np.ndarray
    targets: np.ndarray
    omissions: dict[str, int]

    @property
    def horizon(self):
        return self.targets.shape[1]

    def seasonal(self, hours):
        indices = HISTORY + DELAY + np.arange(self.horizon) - hours
        if (indices < 0).any() or (indices >= HISTORY).any():
            raise ValueError("Seasonal reference must come from the history at the forecast cutoff")
        return self.history[:, indices]

    def tree_features(self, include_calendar=True):
        recent = self.history[:, -24:]
        summary = np.column_stack([
            self.history[:, -1 - np.array(LAGS)],
            self.history[:, -6:].mean(axis=1),
            recent.mean(axis=1),
            self.history.mean(axis=1),
            np.ptp(recent, axis=1),
            self.missing.mean(axis=1),
        ])
        lead = np.broadcast_to(np.arange(1, self.horizon + 1), self.targets.shape)
        parts = [
            np.repeat(summary[:, None, :], self.horizon, axis=1),
            self.seasonal(48)[:, :, None],
            self.seasonal(168)[:, :, None],
            lead[:, :, None],
        ]
        if include_calendar:
            parts.append(self.calendar)
        width = len(TREE_NAMES) if include_calendar else len(TREE_NAMES) - len(CALENDAR_NAMES)
        return np.concatenate(parts, axis=2).reshape(len(self.origins) * self.horizon, width)


def daily_origins(split):
    start, end = (pd.Timestamp(boundary, tz="UTC") for boundary in SPLITS[split])
    # A model fitted or selected before the next split must only use published labels.
    final_origin = end - pd.Timedelta(hours=HORIZON + (0 if split == "test" else DELAY))
    return pd.date_range(start, final_origin, freq="D")


def tuning_origins():
    last_origin = CALIBRATION_START - pd.Timedelta(hours=HORIZON + DELAY)
    validation = daily_origins("validation")
    return validation[validation <= last_origin]


def calendar_features(targets):
    start_et = (targets - pd.Timedelta(hours=1)).tz_convert(ET)
    local_dates = start_et.tz_localize(None).normalize()
    holidays = USFederalHolidayCalendar().holidays(local_dates.min(), local_dates.max())
    hour = start_et.hour.to_numpy()
    weekday = start_et.dayofweek.to_numpy()
    doy = start_et.dayofyear.to_numpy() - 1
    return np.column_stack([
        np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * weekday / 7), np.cos(2 * np.pi * weekday / 7),
        np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
        weekday >= 5, local_dates.isin(holidays),
    ]).astype(np.float32)


def build_windows(raw, origins, *, require_targets=True):
    """Skip paired scoring windows with incomplete targets or long history gaps."""
    origins = pd.DatetimeIndex(origins).tz_convert("UTC")
    raw = raw.sort_index().asfreq("h")
    filled = raw.ffill(limit=6)
    history_offsets = pd.to_timedelta(np.arange(HISTORY + DELAY - 1, DELAY - 1, -1), unit="h")
    target_offsets = pd.to_timedelta(np.arange(1, HORIZON + 1), unit="h")
    kept, histories, missing, calendar, actual = [], [], [], [], []
    omissions = {"missing_target": 0, "unavailable_history": 0}
    for origin in origins:
        target = origin + target_offsets
        values = raw.reindex(target).to_numpy(dtype=float) if require_targets else np.full(HORIZON, np.nan)
        if require_targets and not np.isfinite(values).all():
            omissions["missing_target"] += 1
            continue
        history = origin - history_offsets
        available = filled.reindex(history).to_numpy(dtype=float)
        if not np.isfinite(available).all():
            omissions["unavailable_history"] += 1
            continue
        kept.append(origin)
        histories.append(available)
        missing.append(raw.reindex(history).isna().to_numpy())
        calendar.append(calendar_features(target))
        actual.append(values)

    return Windows(
        pd.DatetimeIndex(kept, tz="UTC"),
        np.asarray(histories, dtype=np.float32).reshape(-1, HISTORY),
        np.asarray(missing, dtype=bool).reshape(-1, HISTORY),
        np.asarray(calendar, dtype=np.float32).reshape(-1, HORIZON, len(CALENDAR_NAMES)),
        np.asarray(actual, dtype=np.float64).reshape(-1, HORIZON),
        omissions,
    )
