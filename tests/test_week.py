import pandas as pd


def test_seven_day_reference_uses_last_available_matching_week():
    from gridcast.week import week_reference_times

    origin = pd.Timestamp("2025-01-06T00:00:00Z")
    refs = week_reference_times(origin)
    assert len(refs) == 168
    assert refs[0] == pd.Timestamp("2024-12-30T01:00:00Z")
    assert refs[165] == pd.Timestamp("2025-01-05T22:00:00Z")
    assert refs[166] == pd.Timestamp("2024-12-29T23:00:00Z")
    assert refs[167] == pd.Timestamp("2024-12-30T00:00:00Z")
    assert refs.max() <= origin - pd.Timedelta(hours=2)
