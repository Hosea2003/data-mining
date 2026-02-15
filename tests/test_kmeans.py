import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from models.kmeans import KMeans
from datasets import load_kmeans_data


class TestKMeans:
    def setup_method(self):
        self.model = KMeans(k=4)

    def test_correct_number_of_clusters(self):
        data = load_kmeans_data()
        labels = self.model.fit(data.values)
        assert len(set(labels)) == 4

    def test_labels_shape(self):
        data = load_kmeans_data()
        labels = self.model.fit(data.values)
        assert len(labels) == 20

    def test_centroids_shape(self):
        data = load_kmeans_data()
        self.model.fit(data.values)
        assert self.model.centroids.shape == (4, 5)

    def test_predict_matches_fit(self):
        data = load_kmeans_data()
        fit_labels = self.model.fit(data.values)
        pred_labels = self.model.predict(data.values)
        np.testing.assert_array_equal(fit_labels, pred_labels)

    def test_inertia_positive(self):
        data = load_kmeans_data()
        self.model.fit(data.values)
        assert self.model.inertia(data.values) > 0

    def test_dataset_has_20_rows_5_cols(self):
        data = load_kmeans_data()
        assert len(data) == 20
        assert data.shape[1] == 5

    def test_summary_contains_cluster_column(self):
        data = load_kmeans_data()
        self.model.fit(data.values)
        result, centroids = self.model.summary(data.values, col_names=list(data.columns))
        assert "Cluster" in result.columns
        assert len(centroids) == 4

    def test_k_equals_4(self):
        assert self.model.k == 4
