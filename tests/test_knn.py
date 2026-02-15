import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from models.knn import KNN
from datasets import load_knn_data


class TestKNN:
    def setup_method(self):
        self.model = KNN(k=4)

    def test_simple_classification(self):
        X_train = np.array([[0, 0], [1, 1], [0, 1], [1, 0],
                            [10, 10], [11, 11], [10, 11], [11, 10]])
        y_train = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        self.model.fit(X_train, y_train)
        preds = self.model.predict(np.array([[0.5, 0.5], [10.5, 10.5]]))
        assert preds[0] == 0
        assert preds[1] == 1

    def test_predict_shape(self):
        X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
        y = np.array([0, 0, 1, 1])
        self.model.fit(X, y)
        preds = self.model.predict(np.array([[2, 3], [6, 7]]))
        assert len(preds) == 2

    def test_confusion_matrix_sums(self):
        data = load_knn_data()
        X = data[["X1", "X2", "X3", "X4"]].values
        y = data["label"].values
        self.model.fit(X, y)
        cm = self.model.confusion_matrix(X, y)
        assert cm["TP"] + cm["TN"] + cm["FP"] + cm["FN"] == len(y)

    def test_score_range(self):
        data = load_knn_data()
        X = data[["X1", "X2", "X3", "X4"]].values
        y = data["label"].values
        self.model.fit(X, y)
        assert 0 <= self.model.score(X, y) <= 1

    def test_dataset_has_20_rows_5_cols(self):
        data = load_knn_data()
        assert len(data) == 20
        assert data.shape[1] == 5

    def test_confusion_matrix_has_tp_tn(self):
        data = load_knn_data()
        X = data[["X1", "X2", "X3", "X4"]].values
        y = data["label"].values
        self.model.fit(X, y)
        cm = self.model.confusion_matrix(X, y)
        assert "TP" in cm and "TN" in cm
        assert "FP" in cm and "FN" in cm

    def test_k_equals_4(self):
        assert self.model.k == 4

    def test_summary_returns_results(self):
        data = load_knn_data()
        X = data[["X1", "X2", "X3", "X4"]].values
        y = data["label"].values
        self.model.fit(X, y)
        df, cm = self.model.summary(X, y, feature_names=["X1", "X2", "X3", "X4"])
        assert len(df) == 20
        assert "y_predicted" in df.columns
