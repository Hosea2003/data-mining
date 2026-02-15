import numpy as np
import pandas as pd
from collections import Counter


class SVM:
    def __init__(self, lr=0.001, lambda_param=0.01, n_iters=1000):
        self.lr = lr
        self.lambda_param = lambda_param
        self.n_iters = n_iters
        self.w = None
        self.b = None

    def fit(self, X, y):
        X = np.array(X)
        y_svm = np.where(np.array(y) <= 0, -1, 1)
        n_features = X.shape[1]
        self.w = np.zeros(n_features)
        self.b = 0

        for _ in range(self.n_iters):
            for idx, x_i in enumerate(X):
                condition = y_svm[idx] * (np.dot(x_i, self.w) + self.b) >= 1
                if condition:
                    self.w -= self.lr * (2 * self.lambda_param * self.w)
                else:
                    self.w -= self.lr * (2 * self.lambda_param * self.w - np.dot(x_i, y_svm[idx]))
                    self.b -= self.lr * (-y_svm[idx])

    def predict(self, X):
        X = np.array(X)
        output = np.dot(X, self.w) + self.b
        return np.where(np.sign(output) == -1, 0, 1)

    def score(self, X, y):
        y_pred = self.predict(X)
        return np.mean(y_pred == np.array(y))

    def confusion_matrix(self, X, y):
        y = np.array(y)
        y_pred = self.predict(X)
        tp = int(np.sum((y_pred == 1) & (y == 1)))
        tn = int(np.sum((y_pred == 0) & (y == 0)))
        fp = int(np.sum((y_pred == 1) & (y == 0)))
        fn = int(np.sum((y_pred == 0) & (y == 1)))
        return {"VP": tp, "VN": tn, "FP": fp, "FN": fn}

    def summary(self, X, y, feature_names=None):
        X_arr = np.array(X)
        y_pred = self.predict(X)
        cols = feature_names or [f"X{i+1}" for i in range(X_arr.shape[1])]
        result = pd.DataFrame(X_arr, columns=cols)
        result["y_réel"] = np.array(y)
        result["y_prédit"] = y_pred
        result["correct"] = (np.array(y) == y_pred)
        cm = self.confusion_matrix(X, y)
        return result, cm
