import numpy as np
import pytest


def test_wape_is_weighted_by_total_load_and_quantiles_are_ordered():
    from gridcast.evaluation import point_metrics, quantile_metrics, ordered_quantiles

    y = np.array([[10.0, 20.0]])
    point = point_metrics(y, np.array([[8.0, 17.0]]))
    assert point["wape_pct"] == pytest.approx(100 * 5 / 30)
    assert point["mae_mw"] == pytest.approx(2.5)
    bands = ordered_quantiles(np.array([[[11.0, 8.0, 9.0], [25.0, 21.0, 19.0]]]))
    result = quantile_metrics(y, bands)
    assert result["coverage_pct"] == 100
    assert result["mean_width_mw"] == pytest.approx(4.5)


def test_validation_can_select_a_different_winner_than_test():
    from gridcast.evaluation import choose_model

    truth = np.array([[10.0, 20.0]])
    predictions = {"weekly": np.array([[12.0, 20.0]]), "lstm": np.array([[10.0, 21.0]])}
    assert choose_model(truth, predictions) == "lstm"
