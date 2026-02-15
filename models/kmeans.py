import numpy as np
import pandas as pd


class KMeans:
    def __init__(self, k=4, max_iter=100):
        self.k = k
        self.max_iter = max_iter
        self.centroids = None
        self.labels = None

    def fit(self, X):
        X = np.array(X)
        np.random.seed(42)
        indices = np.random.choice(X.shape[0], self.k, replace=False)
        self.centroids = X[indices].copy()

        for _ in range(self.max_iter):
            distances = np.linalg.norm(X[:, np.newaxis] - self.centroids, axis=2)
            self.labels = np.argmin(distances, axis=1)

            new_centroids = np.array([X[self.labels == i].mean(axis=0) for i in range(self.k)])
            if np.allclose(self.centroids, new_centroids):
                break
            self.centroids = new_centroids

        return self.labels

    def predict(self, X):
        X = np.array(X)
        distances = np.linalg.norm(X[:, np.newaxis] - self.centroids, axis=2)
        return np.argmin(distances, axis=1)

    def inertia(self, X):
        X = np.array(X)
        total = 0
        for i in range(self.k):
            cluster_points = X[self.labels == i]
            total += np.sum((cluster_points - self.centroids[i]) ** 2)
        return total

    def summary(self, X, col_names=None):
        X = np.array(X)
        cols = col_names or [f"X{i+1}" for i in range(X.shape[1])]
        result = pd.DataFrame(X, columns=cols)
        result["Cluster"] = self.labels
        centroids_df = pd.DataFrame(self.centroids, columns=cols)
        centroids_df.index.name = "Cluster"
        return result, centroids_df
