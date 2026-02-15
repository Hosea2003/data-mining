import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from models.linear_regression import SimpleLinearRegression
from datasets import load_linear_regression_data


class TestSimpleLinearRegression:
    def setup_method(self):
        self.model = SimpleLinearRegression()

    def test_perfect_fit(self):
        x = np.array([1, 2, 3, 4, 5])
        y = np.array([3, 5, 7, 9, 11])
        self.model.fit(x, y)
        assert abs(self.model.a - 2.0) < 1e-10
        assert abs(self.model.b - 1.0) < 1e-10

    def test_r_squared_perfect(self):
        x = np.array([1, 2, 3, 4, 5])
        y = 3 * x + 2
        self.model.fit(x, y)
        assert abs(self.model.r_squared(x, y) - 1.0) < 1e-10

    def test_predict_shape(self):
        x = np.array([1, 2, 3])
        y = np.array([2, 4, 6])
        self.model.fit(x, y)
        preds = self.model.predict(np.array([4, 5]))
        assert len(preds) == 2

    def test_r_squared_range(self):
        data = load_linear_regression_data()
        self.model.fit(data["x"], data["y"])
        r2 = self.model.r_squared(data["x"], data["y"])
        assert 0 <= r2 <= 1

    def test_dataset_has_20_rows(self):
        data = load_linear_regression_data()
        assert len(data) == 20

    def test_summary_returns_dataframe(self):
        data = load_linear_regression_data()
        self.model.fit(data["x"], data["y"])
        df, r2 = self.model.summary(data["x"], data["y"])
        assert len(df) == 20
        assert "y_predicted" in df.columns
        assert isinstance(r2, float)
