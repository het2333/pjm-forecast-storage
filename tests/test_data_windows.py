import numpy as np
import pandas as pd
import pytest


def test_parse_pjm_uses_utc_across_fall_back(tmp_path):
    from gridcast.data import read_balance_file

    file = tmp_path / "balance.csv"
    file.write_text(
        "Balancing Authority,UTC Time at End of Hour,Demand (MW),Local Time at End of Hour\n"
        "PJM,11/06/2022 5:00:00 AM,200,11/06/2022 1:00:00 AM\n"
        "PJM,11/06/2022 6:00:00 AM,,11/06/2022 1:00:00 AM\n"
        "NYIS,11/06/2022 6:00:00 AM,123,11/06/2022 1:00:00 AM\n"
    )
    series = read_balance_file(file)
    assert list(series.index) == [
        pd.Timestamp("2022-11-06T05:00:00Z"), pd.Timestamp("2022-11-06T06:00:00Z")
    ]
    assert series.iloc[0] == 200
    assert np.isnan(series.iloc[1])


def test_source_refuses_duplicate_utc_hours(tmp_path):
    from gridcast.data import read_balance_file

    file = tmp_path / "balance.csv"
    file.write_text(
        "Balancing Authority,UTC Time at End of Hour,Demand (MW)\n"
        "PJM,11/06/2022 5:00:00 AM,200\n"
        "PJM,11/06/2022 5:00:00 AM,240\n"
    )
    with pytest.raises(ValueError, match="duplicate"):
        read_balance_file(file)


def test_origin_inputs_ignore_unavailable_labels_and_target_is_24_hours():
    from gridcast.windows import build_windows

    origin = pd.Timestamp("2024-03-10T00:00:00Z")
    index = pd.date_range(origin - pd.Timedelta(hours=180), periods=205, freq="h")
    raw = pd.Series(np.arange(205, dtype=float) + 500, index=index)
    changed = raw.copy()
    changed.loc[origin - pd.Timedelta(hours=1):] += 5000
    first = build_windows(raw, pd.DatetimeIndex([origin]))
    second = build_windows(changed, pd.DatetimeIndex([origin]))
    np.testing.assert_array_equal(first.history, second.history)
    np.testing.assert_array_equal(first.tree_features(), second.tree_features())
    assert first.history[0, -1] == 678
    assert first.targets.shape == (1, 24)
    assert first.targets[0, 0] == 681
    assert second.targets[0, 0] == 5681


def test_missing_target_skips_window_for_all_models():
    from gridcast.windows import build_windows

    origin = pd.Timestamp("2025-01-01T00:00:00Z")
    index = pd.date_range(origin - pd.Timedelta(days=8), periods=240, freq="h")
    raw = pd.Series(100.0, index=index)
    raw.loc[origin + pd.Timedelta(hours=24)] = np.nan
    windows = build_windows(raw, pd.DatetimeIndex([origin]))
    assert windows.targets.shape == (0, 24)
    assert windows.omissions == {"missing_target": 1, "unavailable_history": 0}


def test_fitted_and_calibration_labels_obey_the_next_start_cutoff():
    from gridcast.windows import daily_origins, tuning_origins

    assert daily_origins("train")[-1] == pd.Timestamp("2023-12-30T00:00:00Z")
    assert tuning_origins()[-1] == pd.Timestamp("2024-06-29T00:00:00Z")
    assert daily_origins("validation")[-1] == pd.Timestamp("2024-12-30T00:00:00Z")
    assert daily_origins("test")[0] == pd.Timestamp("2025-01-01T00:00:00Z")
