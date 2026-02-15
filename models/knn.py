import numpy as np
import pandas as pd
from collections import Counter


class KNN:
    def __init__(self, k=4):
        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        self.X_train = np.array(X)
        self.y_train = np.array(y)

    def predict(self, X):
        X = np.array(X)
        predictions = []
        for point in X:
            distances = np.linalg.norm(self.X_train - point, axis=1)
            k_indices = np.argsort(distances)[:self.k]
            k_labels = self.y_train[k_indices]
            most_common = Counter(k_labels).most_common(1)[0][0]
            predictions.append(most_common)
        return np.array(predictions)

    def score(self, X, y):
        y_pred = self.predict(X)
        return np.mean(y_pred == np.array(y))

    def confusion_matrix(self, X, y):
        y = np.array(y)
        y_pred = self.predict(X)
        tp = np.sum((y_pred == 1) & (y == 1))
        tn = np.sum((y_pred == 0) & (y == 0))
        fp = np.sum((y_pred == 1) & (y == 0))
        fn = np.sum((y_pred == 0) & (y == 1))
        return {"TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn)}

    def summary(self, X, y, feature_names=None):
        X_arr = np.array(X)
        y_pred = self.predict(X)
        cols = feature_names or [f"X{i+1}" for i in range(X_arr.shape[1])]
        result = pd.DataFrame(X_arr, columns=cols)
        result["y_actual"] = np.array(y)
        result["y_predicted"] = y_pred
        result["correct"] = (np.array(y) == y_pred)
        cm = self.confusion_matrix(X, y)
        return result, cm
