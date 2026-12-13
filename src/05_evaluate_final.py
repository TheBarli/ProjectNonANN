"""Fase 5: Evaluasi final satu kali pada held-out test set dan analisis error."""

import json
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from utils import (
    FIGURES_DIR,
    MODELS_DIR,
    NUMERIC_FEATURES,
    TABLES_DIR,
    load_split_data,
    save_table,
)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    filename: str,
    title: str,
    normalized: bool = False,
) -> None:
    """Buat heatmap confusion matrix 22x22 (raw atau normalized)."""
    if normalized:
        row_sums = cm.sum(axis=1, keepdims=True)
        matrix = np.divide(
            cm.astype(float),
            row_sums,
            out=np.zeros(cm.shape, dtype=float),
            where=row_sums != 0,
        )
        fmt = ".2f"
        vmin, vmax = 0.0, 1.0
    else:
        matrix = cm
        fmt = "d"
        vmin, vmax = 0, int(cm.max())

    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        vmin=vmin,
        vmax=vmax,
        linewidths=0.3,
        linecolor="#E5E8E8",
        cbar_kws={"shrink": 0.8},
        annot_kws={"size": 7.5},
        ax=ax,
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Prediksi Model (Predicted Label)", fontsize=11)
    ax.set_ylabel("Label Sebenarnya (True Label)", fontsize=11)
    plt.xticks(rotation=45, ha="right", fontsize=8.5)
    plt.yticks(rotation=0, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=300)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    best_model_path = MODELS_DIR / "best_model.joblib"
    best_info_path = TABLES_DIR / "best_model_info.json"
    if not best_model_path.exists() or not best_info_path.exists():
        raise FileNotFoundError("Model terbaik belum ada. Jalankan src/04_tune_best.py terlebih dahulu.")

    best_model = joblib.load(best_model_path)
    best_info = json.loads(best_info_path.read_text(encoding="utf-8"))
    model_name = best_info["selected_model"]

    _, X_test, _, y_test, label_encoder = load_split_data()
    class_names = list(label_encoder.classes_)

    # Evaluasi satu kali pada held-out test set
    t0 = time.perf_counter()
    y_pred = best_model.predict(X_test)
    pred_time_s = time.perf_counter() - t0

    acc = float(accuracy_score(y_test, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )

    metrics_df = pd.DataFrame(
        [
            {
                "metric": "Accuracy",
                "macro": round(acc, 6),
                "weighted": round(acc, 6),
                "macro_pct": round(100.0 * acc, 2),
                "weighted_pct": round(100.0 * acc, 2),
            },
            {
                "metric": "Precision",
                "macro": round(float(p_macro), 6),
                "weighted": round(float(p_weighted), 6),
                "macro_pct": round(100.0 * float(p_macro), 2),
                "weighted_pct": round(100.0 * float(p_weighted), 2),
            },
            {
                "metric": "Recall",
                "macro": round(float(r_macro), 6),
                "weighted": round(float(r_weighted), 6),
                "macro_pct": round(100.0 * float(r_macro), 2),
                "weighted_pct": round(100.0 * float(r_weighted), 2),
            },
            {
                "metric": "F1-score",
                "macro": round(float(f1_macro), 6),
                "weighted": round(float(f1_weighted), 6),
                "macro_pct": round(100.0 * float(f1_macro), 2),
                "weighted_pct": round(100.0 * float(f1_weighted), 2),
            },
        ]
    )
    save_table(metrics_df, "final_test_metrics", index=False)

    # Classification report per kelas
    report_dict = classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_rows = []
    for cname in class_names:
        vals = report_dict[cname]
        report_rows.append(
            {
                "class_label": cname,
                "precision": round(float(vals["precision"]), 4),
                "recall": round(float(vals["recall"]), 4),
                "f1_score": round(float(vals["f1-score"]), 4),
                "support": int(vals["support"]),
            }
        )
    report_df = pd.DataFrame(report_rows)
    save_table(report_df, "classification_report_per_class", index=False)

    # Confusion matrix 22x22
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_df.index.name = "true_label"
    save_table(cm_df, "confusion_matrix_raw", index=True)

    plot_confusion_matrix(
        cm,
        class_names,
        "fig_4_8_confusion_matrix_raw.png",
        f"Confusion Matrix (Jumlah Sampel) — {model_name} pada Test Set (n={len(y_test)})",
        normalized=False,
    )
    plot_confusion_matrix(
        cm,
        class_names,
        "fig_4_9_confusion_matrix_normalized.png",
        f"Confusion Matrix (Normalized) — {model_name} pada Test Set (n={len(y_test)})",
        normalized=True,
    )

    # Analisis error / misclassification
    err_mask = y_test != y_pred
    err_indices = np.where(err_mask)[0]
    mis_rows = []
    for idx in err_indices:
        row_data = {
            "test_row_idx": int(idx),
            "true_label": class_names[int(y_test[idx])],
            "predicted_label": class_names[int(y_pred[idx])],
        }
        for feat in NUMERIC_FEATURES:
            row_data[feat] = round(float(X_test.loc[idx, feat]), 4)
        mis_rows.append(row_data)

    if mis_rows:
        mis_df = pd.DataFrame(mis_rows)
        pairs_df = (
            mis_df.groupby(["true_label", "predicted_label"], as_index=False)
            .size()
            .rename(columns={"size": "error_count"})
            .sort_values("error_count", ascending=False)
            .reset_index(drop=True)
        )
    else:
        mis_df = pd.DataFrame(
            columns=["test_row_idx", "true_label", "predicted_label", *NUMERIC_FEATURES]
        )
        pairs_df = pd.DataFrame(columns=["true_label", "predicted_label", "error_count"])

    save_table(mis_df, "misclassifications", index=False)
    save_table(pairs_df, "misclassification_pairs", index=False)

    eval_summary = {
        "model": model_name,
        "n_test": int(len(y_test)),
        "n_correct": int((~err_mask).sum()),
        "n_errors": int(err_mask.sum()),
        "accuracy": round(acc, 6),
        "precision_macro": round(float(p_macro), 6),
        "recall_macro": round(float(r_macro), 6),
        "f1_macro": round(float(f1_macro), 6),
        "precision_weighted": round(float(p_weighted), 6),
        "recall_weighted": round(float(r_weighted), 6),
        "f1_weighted": round(float(f1_weighted), 6),
        "predict_time_s": round(float(pred_time_s), 6),
    }
    (TABLES_DIR / "final_eval_summary.json").write_text(
        json.dumps(eval_summary, indent=2), encoding="utf-8"
    )

    print("=== FASE 5: EVALUASI FINAL (TEST SET) SELESAI ===")
    print(f"Model           : {model_name}")
    print(f"Correct / Total : {eval_summary['n_correct']} / {eval_summary['n_test']} (Error: {eval_summary['n_errors']})")
    print(f"Accuracy        : {acc:.4f} ({100*acc:.2f}%)")
    print(f"Macro F1-score  : {f1_macro:.4f} ({100*f1_macro:.2f}%)")
    if len(pairs_df) > 0:
        print("\nPasangan Misclassification:")
        print(pairs_df.to_string(index=False))
    else:
        print("\nTidak ada kesalahan klasifikasi pada test set.")


if __name__ == "__main__":
    main()
