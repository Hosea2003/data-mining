import numpy as np
import pandas as pd


class PolynomialRegression:
    def __init__(self, degree=2):
        self.degree = degree
        self.coefficients = None

    def _poly_features(self, x):
        x = np.array(x)
        return np.column_stack([x ** i for i in range(self.degree + 1)])

    def fit(self, x, y):
        X_poly = self._poly_features(x)
        self.coefficients = np.linalg.lstsq(X_poly, np.array(y), rcond=None)[0]

    def predict(self, x):
        X_poly = self._poly_features(x)
        return X_poly @ self.coefficients

    def r_squared(self, x, y):
        y = np.array(y)
        y_pred = self.predict(x)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - ss_res / ss_tot

    def summary(self, x, y):
        y_pred = self.predict(x)
        r2 = self.r_squared(x, y)
        return pd.DataFrame({
            "x": np.round(np.array(x), 2),
            "y_réel": np.round(np.array(y), 2),
            "y_prédit": np.round(y_pred, 2),
            "résidu": np.round(np.array(y) - y_pred, 2),
        }), r2
