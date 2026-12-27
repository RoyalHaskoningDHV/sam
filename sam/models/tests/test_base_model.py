import numpy as np
import pandas as pd
import pytest
from sam.models import (
    ConstantTimeseriesRegressor,
    LassoTimeseriesRegressor,
    MLPTimeseriesRegressor,
)


@pytest.fixture
def X():
    return pd.DataFrame({"x": range(5)}, index=pd.date_range("2020-01-01", periods=5))


@pytest.mark.parametrize("quantiles", [(0.2, -0.1), [1.1], np.array([0.3, np.nan]), ["0.5"]])
def test_invalid_quantiles(X, quantiles):
    model = MLPTimeseriesRegressor(quantiles=quantiles)
    with pytest.raises(ValueError, match=r"quantiles.*\[0, 1\]"):
        model.preprocess_fit(X, X["x"])


def test_invalid_quantiles_after_set_params(X):
    model = LassoTimeseriesRegressor()
    model.set_params(quantiles=[0.1, np.inf])
    with pytest.raises(ValueError, match=r"quantiles.*\[0, 1\]"):
        model.fit(X, X["x"])


@pytest.mark.parametrize("quantiles", [(), [0, 1], (0.25, 0.75), np.array([0.0, 0.5, 1.0])])
def test_valid_quantiles(X, quantiles):
    model = ConstantTimeseriesRegressor(quantiles=quantiles)
    model.fit(X, X["x"])
    np.testing.assert_allclose(model.model_.model_quantiles_, np.quantile(X["x"], quantiles))
