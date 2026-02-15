import numpy as np
import pandas as pd


class SimpleLinearRegression:
    def __init__(self):
        self.a = None
        self.b = None

    def fit(self, x, y):
        x, y = np.array(x), np.array(y)
        n = len(x)
        self.a = (n * np.sum(x * y) - np.sum(x) * np.sum(y)) / (n * np.sum(x**2) - np.sum(x)**2)
        self.b = np.mean(y) - self.a * np.mean(x)

    def predict(self, x):
        return self.a * np.array(x) + self.b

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
            "x": np.round(x, 2),
            "y_actual": np.round(y, 2),
            "y_predicted": np.round(y_pred, 2),
            "residual": np.round(np.array(y) - y_pred, 2),
        }), r2
