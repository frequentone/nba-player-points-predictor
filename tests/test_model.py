from nba_props.model import prediction_interval


def test_prediction_interval_is_symmetric_around_point_estimate():
    low, high = prediction_interval(25.0, mae=3.92)
    assert high - 25.0 == 25.0 - low


def test_prediction_interval_does_not_go_negative():
    low, _ = prediction_interval(2.0, mae=3.92)
    assert low == 0.0
