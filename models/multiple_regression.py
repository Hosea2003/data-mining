import numpy as np
import pandas as pd


class MultipleLinearRegression:
    def __init__(self):
        self.coefficients = None

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        ones = np.ones((X.shape[0], 1))
        X_b = np.hstack([ones, X])
        self.coefficients = np.linalg.lstsq(X_b, y, rcond=None)[0]

    def predict(self, X):
        X = np.array(X)
        ones = np.ones((X.shape[0], 1))
        X_b = np.hstack([ones, X])
        return X_b @ self.coefficients

    def r_squared(self, X, y):
        y = np.array(y)
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - ss_res / ss_tot

    def summary(self, X, y, feature_names=None):
        y_pred = self.predict(X)
        r2 = self.r_squared(X, y)
        result = pd.DataFrame(np.array(X), columns=feature_names or [f"X{i+1}" for i in range(X.shape[1])])
        result["y_actual"] = np.round(y, 2)
        result["y_predicted"] = np.round(y_pred, 2)
        result["residual"] = np.round(np.array(y) - y_pred, 2)
        return result, r2
