import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from models.polynomial_regression import PolynomialRegression
from datasets import load_polynomial_regression_data


class TestPolynomialRegression:
    def setup_method(self):
        self.model = PolynomialRegression(degree=3)

    def test_perfect_quadratic(self):
        model = PolynomialRegression(degree=2)
        x = np.array([1, 2, 3, 4, 5])
        y = 2 * x**2 - 3 * x + 1
        model.fit(x, y)
        assert abs(model.r_squared(x, y) - 1.0) < 1e-8

    def test_predict_shape(self):
        x = np.array([1, 2, 3, 4, 5])
        y = x**2
        self.model.fit(x, y)
        preds = self.model.predict(np.array([6, 7]))
        assert len(preds) == 2

    def test_coefficients_count(self):
        x = np.array([1, 2, 3, 4, 5])
        y = x**3
        self.model.fit(x, y)
        assert len(self.model.coefficients) == 4  # degree 3 + intercept

    def test_r_squared_range(self):
        data = load_polynomial_regression_data()
        self.model.fit(data["x"], data["y"])
        r2 = self.model.r_squared(data["x"], data["y"])
        assert 0 <= r2 <= 1

    def test_dataset_has_20_rows(self):
        data = load_polynomial_regression_data()
        assert len(data) == 20

    def test_summary_returns_dataframe(self):
        data = load_polynomial_regression_data()
        self.model.fit(data["x"], data["y"])
        df, r2 = self.model.summary(data["x"], data["y"])
        assert len(df) == 20
        assert "y_prédit" in df.columns
        assert isinstance(r2, float)

    def test_degree_2_has_3_coefficients(self):
        model = PolynomialRegression(degree=2)
        x = np.array([1, 2, 3, 4, 5])
        y = x**2
        model.fit(x, y)
        assert len(model.coefficients) == 3
