import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from datasets import (
    load_linear_regression_data,
    load_multiple_regression_data,
    load_kmeans_data,
    load_knn_data,
    load_polynomial_regression_data,
    load_svm_data,
)
from models.linear_regression import SimpleLinearRegression
from models.multiple_regression import MultipleLinearRegression
from models.kmeans import KMeans
from models.knn import KNN
from models.polynomial_regression import PolynomialRegression
from models.svm import SVM

matplotlib.rcParams["figure.dpi"] = 120

DARK_BG = "#1a1a2e"
HEADER_BG = "#16213e"
ROW_EVEN = "#1a1a2e"
ROW_ODD = "#0f3460"
HEADER_TEXT = "#a8e6cf"
CELL_TEXT = "#e0e0e0"
ACCENT = "#e94560"


def render_table(ax, df, title, highlight_col=None, metrics_text=""):
    ax.set_facecolor(DARK_BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    n_rows, n_cols = df.shape
    col_w = 1.0 / n_cols
    row_h = 0.85 / (n_rows + 1)
    y_top = 0.95

    ax.text(0.5, y_top + 0.02, title, color=ACCENT, fontsize=12,
            fontweight="bold", ha="center", va="bottom", transform=ax.transAxes)

    for j, col in enumerate(df.columns):
        x = j * col_w
        rect = plt.Rectangle((x, y_top - row_h), col_w, row_h,
                              facecolor=HEADER_BG, edgecolor="#2a2a4a", linewidth=0.5)
        ax.add_patch(rect)
        ax.text(x + col_w / 2, y_top - row_h / 2, str(col),
                color=HEADER_TEXT, fontsize=8, fontweight="bold", ha="center", va="center")

    for i in range(n_rows):
        y = y_top - (i + 2) * row_h
        bg = ROW_EVEN if i % 2 == 0 else ROW_ODD
        for j, col in enumerate(df.columns):
            x = j * col_w
            fc = bg
            if highlight_col and col == highlight_col:
                fc = "#533483"
            rect = plt.Rectangle((x, y), col_w, row_h,
                                 facecolor=fc, edgecolor="#2a2a4a", linewidth=0.3)
            ax.add_patch(rect)
            val = df.iloc[i, j]
            text = f"{val:.2f}" if isinstance(val, float) else str(val)
            ax.text(x + col_w / 2, y + row_h / 2, text,
                    color=CELL_TEXT, fontsize=7, ha="center", va="center")

    if metrics_text:
        ax.text(0.5, 0.02, metrics_text, color=ACCENT, fontsize=10,
                fontweight="bold", ha="center", va="bottom", transform=ax.transAxes)


def save_single(df, title, filename, highlight_col=None, metrics_text=""):
    fig, ax = plt.subplots(figsize=(10, 9), facecolor=DARK_BG)
    render_table(ax, df, title, highlight_col, metrics_text)
    plt.savefig(f"visualizations/{filename}", facecolor=DARK_BG, bbox_inches="tight")
    plt.close()
    print(f"  -> visualizations/{filename}")


# ── 1. Régression Linéaire Simple ──
print("=" * 50)
print("1. RÉGRESSION LINÉAIRE SIMPLE")
print("=" * 50)
data_lr = load_linear_regression_data()
model_lr = SimpleLinearRegression()
model_lr.fit(data_lr["x"], data_lr["y"])
summary_lr, r2_lr = model_lr.summary(data_lr["x"], data_lr["y"])
summary_lr.columns = ["x", "y_réel", "y_prédit", "résidu"]
print(summary_lr.to_string(index=False))
print(f"\n  a = {model_lr.a:.4f}, b = {model_lr.b:.4f}")
print(f"  R² = {r2_lr:.4f}")
save_single(summary_lr, "Régression Linéaire Simple", "regression_lineaire_simple.png",
            highlight_col="y_prédit",
            metrics_text=f"a = {model_lr.a:.4f}   b = {model_lr.b:.4f}   R² = {r2_lr:.4f}")

# ── 2. Régression Linéaire Multiple ──
print("\n" + "=" * 50)
print("2. RÉGRESSION LINÉAIRE MULTIPLE")
print("=" * 50)
data_mr = load_multiple_regression_data()
X_mr = data_mr[["X1", "X2", "X3", "X4"]].values
y_mr = data_mr["y"].values
model_mr = MultipleLinearRegression()
model_mr.fit(X_mr, y_mr)
summary_mr, r2_mr = model_mr.summary(X_mr, y_mr, feature_names=["X1", "X2", "X3", "X4"])
summary_mr.columns = ["X1", "X2", "X3", "X4", "y_réel", "y_prédit", "résidu"]
print(summary_mr.to_string(index=False))
print(f"\n  Coefficients: {np.round(model_mr.coefficients, 4)}")
print(f"  R² = {r2_mr:.4f}")
save_single(summary_mr, "Régression Linéaire Multiple", "regression_lineaire_multiple.png",
            highlight_col="y_prédit",
            metrics_text=f"R² = {r2_mr:.4f}")

# ── 3. Régression Polynomiale ──
print("\n" + "=" * 50)
print("3. RÉGRESSION POLYNOMIALE (degré 3)")
print("=" * 50)
data_pr = load_polynomial_regression_data()
model_pr = PolynomialRegression(degree=3)
model_pr.fit(data_pr["x"], data_pr["y"])
summary_pr, r2_pr = model_pr.summary(data_pr["x"], data_pr["y"])
print(summary_pr.to_string(index=False))
print(f"\n  Coefficients: {np.round(model_pr.coefficients, 4)}")
print(f"  R² = {r2_pr:.4f}")
save_single(summary_pr, "Régression Polynomiale (degré 3)", "regression_polynomiale.png",
            highlight_col="y_prédit",
            metrics_text=f"Coefficients: {np.round(model_pr.coefficients, 4)}   R² = {r2_pr:.4f}")

# ── 4. K-Means (k=4) ──
print("\n" + "=" * 50)
print("4. K-MEANS (k=4)")
print("=" * 50)
data_km = load_kmeans_data()
model_km = KMeans(k=4)
model_km.fit(data_km.values)
summary_km, centroids = model_km.summary(data_km.values, col_names=list(data_km.columns))
summary_km.columns = ["X1", "X2", "X3", "X4", "X5", "Groupe"]
print(summary_km.to_string(index=False))
print(f"\nCentroïdes:\n{centroids.to_string()}")
print(f"  Inertie = {model_km.inertia(data_km.values):.4f}")
save_single(summary_km, "K-Means (k=4)", "kmeans.png",
            highlight_col="Groupe",
            metrics_text=f"Inertie = {model_km.inertia(data_km.values):.4f}")

# ── 5. K-NN (k=4) ──
print("\n" + "=" * 50)
print("5. K-NN (k=4)")
print("=" * 50)
data_knn = load_knn_data()
X_knn = data_knn[["X1", "X2", "X3", "X4"]].values
y_knn = data_knn["label"].values
model_knn = KNN(k=4)
model_knn.fit(X_knn, y_knn)
summary_knn, cm_knn = model_knn.summary(X_knn, y_knn, feature_names=["X1", "X2", "X3", "X4"])
knn_display = summary_knn.drop(columns=["correct"])
knn_display.columns = ["X1", "X2", "X3", "X4", "y_réel", "y_prédit"]
print(knn_display.to_string(index=False))
acc_knn = model_knn.score(X_knn, y_knn)
print(f"\n  Précision = {acc_knn:.4f}")
print(f"  VP={cm_knn['TP']}, VN={cm_knn['TN']}, FP={cm_knn['FP']}, FN={cm_knn['FN']}")
save_single(knn_display, "K-NN Classification (k=4)", "knn.png",
            highlight_col="y_prédit",
            metrics_text=f"VP={cm_knn['TP']}  VN={cm_knn['TN']}  FP={cm_knn['FP']}  FN={cm_knn['FN']}  Précision={acc_knn:.4f}")

# ── 6. SVM ──
print("\n" + "=" * 50)
print("6. SVM (Support Vector Machine)")
print("=" * 50)
data_svm = load_svm_data()
X_svm = data_svm[["X1", "X2", "X3", "X4"]].values
y_svm = data_svm["label"].values
model_svm = SVM(lr=0.001, lambda_param=0.01, n_iters=1000)
model_svm.fit(X_svm, y_svm)
summary_svm, cm_svm = model_svm.summary(X_svm, y_svm, feature_names=["X1", "X2", "X3", "X4"])
svm_display = summary_svm.drop(columns=["correct"])
print(svm_display.to_string(index=False))
acc_svm = model_svm.score(X_svm, y_svm)
print(f"\n  Précision = {acc_svm:.4f}")
print(f"  VP={cm_svm['VP']}, VN={cm_svm['VN']}, FP={cm_svm['FP']}, FN={cm_svm['FN']}")
save_single(svm_display, "SVM (Support Vector Machine)", "svm.png",
            highlight_col="y_prédit",
            metrics_text=f"VP={cm_svm['VP']}  VN={cm_svm['VN']}  FP={cm_svm['FP']}  FN={cm_svm['FN']}  Précision={acc_svm:.4f}")

print("\n" + "=" * 50)
print("Toutes les visualisations ont été sauvegardées dans visualizations/")
