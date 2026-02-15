import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from models.multiple_regression import MultipleLinearRegression
from datasets import load_multiple_regression_data


class TestMultipleLinearRegression:
    def setup_method(self):
        self.model = MultipleLinearRegression()

    def test_perfect_fit(self):
        X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
        y = 2 * X[:, 0] + 3 * X[:, 1] + 1
        self.model.fit(X, y)
        r2 = self.model.r_squared(X, y)
        assert abs(r2 - 1.0) < 1e-8

    def test_predict_shape(self):
        X = np.array([[1, 2], [3, 4], [5, 6]])
        y = np.array([5, 11, 17])
        self.model.fit(X, y)
        preds = self.model.predict(np.array([[7, 8]]))
        assert len(preds) == 1

    def test_coefficients_count(self):
        X = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])
        y = np.array([6, 15, 24, 33])
        self.model.fit(X, y)
        assert len(self.model.coefficients) == 4  # intercept + 3

    def test_r_squared_range(self):
        data = load_multiple_regression_data()
        X = data[["X1", "X2", "X3", "X4"]].values
        y = data["y"].values
        self.model.fit(X, y)
        r2 = self.model.r_squared(X, y)
        assert 0 <= r2 <= 1

    def test_dataset_has_20_rows_5_cols(self):
        data = load_multiple_regression_data()
        assert len(data) == 20
        assert data.shape[1] == 5

    def test_summary_returns_dataframe(self):
        data = load_multiple_regression_data()
        X = data[["X1", "X2", "X3", "X4"]].values
        y = data["y"].values
        self.model.fit(X, y)
        df, r2 = self.model.summary(X, y, feature_names=["X1", "X2", "X3", "X4"])
        assert len(df) == 20
        assert "y_predicted" in df.columns
