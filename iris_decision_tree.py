"""
Script untuk membangun dan mengevaluasi model Decision Tree pada dataset Iris.

Fitur yang digunakan:
    - sepal length (cm)
    - sepal width (cm)
    - petal length (cm)
    - petal width (cm)

Langkah yang dilakukan:
    1. Memuat dataset iris dari scikit‑learn sebagai DataFrame.
    2. Membagi data menjadi data latih dan data uji (70/30) secara stratifikasi.
    3. Melatih beberapa model DecisionTreeClassifier dengan variasi nilai max_depth.
    4. Mengevaluasi kinerja setiap model menggunakan Accuracy, Precision, Recall dan F1‑score.
    5. Memilih model terbaik (berdasarkan F1‑score tertinggi) dan menampilkan laporan klasifikasi serta confusion matrix.
    6. Menyimpan visualisasi pohon keputusan terbaik dalam file PNG.

Untuk menjalankan script, pastikan dependensi scikit‑learn, pandas dan matplotlib terinstal.
"""

from __future__ import annotations

from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
import pandas as pd
import matplotlib.pyplot as plt


def train_and_evaluate_decision_tree():
    """Melatih beberapa model DecisionTreeClassifier pada dataset Iris dan
    mengembalikan DataFrame hasil evaluasi serta model terbaik.

    Returns
    -------
    results_df : pandas.DataFrame
        Tabel hasil evaluasi untuk setiap nilai max_depth.
    best_model : DecisionTreeClassifier
        Model dengan nilai F1‑score tertinggi.
    best_depth : int | None
        Nilai max_depth terbaik.
    """
    # Memuat data iris
    iris = load_iris(as_frame=True)
    X = iris.data
    y = iris.target

    # Split data (70% train, 30% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # Uji beberapa nilai max_depth
    max_depths = [None, 2, 3, 4, 5]
    records: list[dict[str, float | int | None]] = []

    for depth in max_depths:
        clf = DecisionTreeClassifier(max_depth=depth, random_state=42)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        records.append(
            {
                "max_depth": depth,
                "accuracy": accuracy_score(y_test, y_pred),
                "precision": precision_score(y_test, y_pred, average="macro"),
                "recall": recall_score(y_test, y_pred, average="macro"),
                "f1_score": f1_score(y_test, y_pred, average="macro"),
            }
        )

    # Hasil evaluasi sebagai DataFrame
    results_df = pd.DataFrame(records)

    # Menentukan model terbaik berdasarkan F1‑score
    best_idx = results_df["f1_score"].idxmax()
    best_depth = results_df.loc[best_idx, "max_depth"]
    # Konversi NaN menjadi None
    if best_depth != best_depth:  # periksa NaN
        best_depth_param: int | None = None
    else:
        best_depth_param = int(best_depth) if best_depth is not None else None

    # Latih model terbaik
    best_model = DecisionTreeClassifier(max_depth=best_depth_param, random_state=42)
    best_model.fit(X_train, y_train)

    # Tampilkan classification report dan confusion matrix
    y_pred_final = best_model.predict(X_test)
    print("Classification report for best model (max_depth = {}):".format(best_depth_param))
    print(classification_report(y_test, y_pred_final))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred_final))

    # Simpan visualisasi pohon
    fig, ax = plt.subplots(figsize=(10, 8))
    plot_tree(
        best_model,
        feature_names=iris.feature_names,
        class_names=iris.target_names,
        filled=True,
        ax=ax,
    )
    plt.title(f"Decision Tree (max_depth={best_depth_param})")
    fig.savefig("iris_decision_tree.png")
    plt.close(fig)

    return results_df, best_model, best_depth_param


if __name__ == "__main__":
    results, model, depth = train_and_evaluate_decision_tree()
    print("\nEvaluation results:")
    print(results)