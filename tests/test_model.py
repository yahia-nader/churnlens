import pytest

from churnlens import make_synthetic_churn_data, train_baseline


def test_baseline_returns_metrics_and_predictions():
    data = make_synthetic_churn_data(500)
    result = train_baseline(data, threshold=0.4)
    assert {"precision", "recall", "f1", "roc_auc", "pr_auc"} <= set(result.metrics)
    assert len(result.predictions) > 0
    assert result.predictions["churn_probability"].between(0, 1).all()


def test_invalid_threshold_is_rejected():
    data = make_synthetic_churn_data(300)
    with pytest.raises(ValueError):
        train_baseline(data, threshold=1.0)


def test_missing_target_is_rejected():
    data = make_synthetic_churn_data(300).drop(columns=["churn"])
    with pytest.raises(ValueError):
        train_baseline(data)
