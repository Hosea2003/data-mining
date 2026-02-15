import numpy as np
import pandas as pd


def load_linear_regression_data():
    """Simple linear regression: 1 feature (x) -> 1 target (y), 20 rows."""
    np.random.seed(10)
    x = np.linspace(1, 20, 20)
    y = 2.5 * x + 3 + np.random.normal(0, 2, 20)
    return pd.DataFrame({"x": np.round(x, 1), "y": np.round(y, 1)})


def load_multiple_regression_data():
    """Multiple regression: 4 features (X1-X4) -> 1 target (y), 20 rows, 5 columns."""
    np.random.seed(20)
    n = 20
    X1 = np.round(np.random.uniform(1, 10, n), 1)
    X2 = np.round(np.random.uniform(2, 8, n), 1)
    X3 = np.round(np.random.uniform(0, 5, n), 1)
    X4 = np.round(np.random.uniform(3, 12, n), 1)
    y = np.round(1.5 * X1 + 2.0 * X2 - 0.8 * X3 + 0.5 * X4 + np.random.normal(0, 2, n), 1)
    return pd.DataFrame({"X1": X1, "X2": X2, "X3": X3, "X4": X4, "y": y})


def load_kmeans_data():
    """K-Means: 5 columns (X1-X5), 20 rows, 4 natural clusters."""
    data = {
        "X1": [2.1, 2.3, 2.0, 2.4, 2.5,
               8.1, 8.3, 8.0, 8.2, 8.4,
               5.1, 5.3, 5.0, 5.2, 5.4,
               12.1, 12.3, 12.0, 12.2, 12.4],
        "X2": [3.4, 3.1, 3.6, 3.3, 3.2,
               7.2, 7.5, 7.8, 7.1, 7.3,
               5.3, 5.1, 5.5, 5.4, 5.2,
               11.2, 11.5, 11.8, 11.1, 11.3],
        "X3": [1.2, 1.4, 1.1, 1.3, 1.5,
               9.3, 9.1, 9.4, 9.2, 9.5,
               5.2, 5.4, 5.1, 5.3, 5.5,
               13.3, 13.1, 13.4, 13.2, 13.5],
        "X4": [4.5, 4.2, 4.8, 4.1, 4.3,
               6.4, 6.2, 6.6, 6.3, 6.5,
               5.4, 5.2, 5.6, 5.1, 5.3,
               10.4, 10.2, 10.6, 10.3, 10.5],
        "X5": [2.0, 1.8, 2.2, 1.9, 2.1,
               8.0, 7.8, 8.2, 7.9, 8.1,
               4.9, 5.1, 4.8, 5.0, 5.2,
               11.0, 10.8, 11.2, 10.9, 11.1],
    }
    return pd.DataFrame(data)


def load_knn_data():
    """K-NN classification: 4 features (X1-X4) + 1 label, 20 rows, 5 columns."""
    data = {
        "X1": [1.0, 1.2, 1.5, 1.3, 1.1,
               5.0, 5.3, 5.1, 5.4, 5.2,
               9.0, 9.2, 8.8, 9.1, 9.3,
               3.0, 3.2, 7.0, 7.2, 7.1],
        "X2": [2.0, 2.3, 2.1, 2.4, 2.2,
               6.0, 6.2, 5.8, 6.1, 6.3,
               10.0, 10.1, 9.9, 10.2, 9.8,
               3.5, 3.3, 7.5, 7.8, 7.6],
        "X3": [0.5, 0.7, 0.3, 0.6, 0.4,
               3.5, 3.8, 3.2, 3.6, 3.4,
               7.0, 7.2, 6.8, 7.1, 7.3,
               1.5, 1.3, 5.0, 5.2, 5.1],
        "X4": [1.5, 1.8, 1.2, 1.6, 1.4,
               4.5, 4.8, 4.2, 4.6, 4.4,
               8.5, 8.7, 8.3, 8.6, 8.4,
               2.5, 2.3, 6.0, 6.2, 6.1],
        "label": [0, 0, 0, 0, 0,
                  1, 1, 1, 1, 1,
                  1, 1, 1, 1, 1,
                  0, 0, 1, 1, 1],
    }
    return pd.DataFrame(data)


def load_polynomial_regression_data():
    np.random.seed(30)
    x = np.linspace(-3, 3, 20)
    y = 0.5 * x**3 - 2 * x**2 + x + 5 + np.random.normal(0, 1.5, 20)
    return pd.DataFrame({"x": np.round(x, 2), "y": np.round(y, 2)})


def load_svm_data():
    data = {
        "X1": [1.2, 1.5, 1.8, 2.0, 1.3,
               1.6, 1.9, 2.1, 1.4, 1.7,
               6.0, 6.3, 6.5, 6.8, 7.0,
               6.2, 6.6, 6.9, 7.1, 6.4],
        "X2": [2.0, 2.3, 1.8, 2.5, 2.1,
               1.9, 2.4, 2.2, 2.6, 1.7,
               7.5, 7.8, 7.2, 8.0, 7.6,
               7.3, 7.9, 8.1, 7.4, 7.7],
        "X3": [0.8, 1.0, 0.6, 1.2, 0.9,
               0.7, 1.1, 0.5, 1.3, 0.4,
               5.5, 5.8, 5.2, 6.0, 5.6,
               5.3, 5.9, 6.1, 5.4, 5.7],
        "X4": [1.5, 1.8, 1.3, 2.0, 1.6,
               1.4, 1.9, 1.2, 2.1, 1.1,
               6.5, 6.8, 6.2, 7.0, 6.6,
               6.3, 6.9, 7.1, 6.4, 6.7],
        "label": [0, 0, 0, 0, 0,
                  0, 0, 0, 0, 0,
                  1, 1, 1, 1, 1,
                  1, 1, 1, 1, 1],
    }
    return pd.DataFrame(data)
