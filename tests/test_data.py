import pandas as pd
import pytest

from churnlens import make_synthetic_churn_data


def test_generator_is_reproducible():
    first = make_synthetic_churn_data(300, random_state=7)
    second = make_synthetic_churn_data(300, random_state=7)
    pd.testing.assert_frame_equal(first, second)


def test_generator_has_expected_columns_and_binary_target():
    data = make_synthetic_churn_data(300)
    assert "churn" in data.columns
    assert set(data["churn"].unique()).issubset({0, 1})
    assert len(data) == 300


def test_generator_rejects_too_small_sample():
    with pytest.raises(ValueError):
        make_synthetic_churn_data(20)
