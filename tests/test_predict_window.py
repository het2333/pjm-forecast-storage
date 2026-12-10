import numpy as np
import pandas as pd


def test_prospective_window_does_not_require_any_future_load():
    from gridcast.windows import build_windows

    origin = pd.Timestamp("2025-09-09T00:00:00Z")
    index = pd.date_range(end=origin - pd.Timedelta(hours=2), periods=180, freq="h")
    available = pd.Series(100_000.0, index=index)
    window = build_windows(available, pd.DatetimeIndex([origin]), require_targets=False)
    assert window.targets.shape == (1, 24)
    assert np.isnan(window.targets).all()
    assert window.seasonal(48).shape == (1, 24)
    assert np.isfinite(window.tree_features()).all()
