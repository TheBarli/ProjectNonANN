"""Fase 3: Perbandingan model klasifikasi non-ANN dengan Stratified 5-Fold CV."""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold, cross_validate

from utils import (
    FIGURES_DIR,
    RANDOM_STATE,
    get_candidate_models,
    load_split_data,
    save_table,
)


SCORING = {
    "accuracy": "accuracy",
    "precision_macro": "precision_macro",
    "recall_macro": "recall_macro",
    "f1_macro": "f1_macro",
}


def plot_cv_boxplot(folds_df: pd.DataFrame, model_order: list[str]) -> None:
    """Buat boxplot distribusi skor CV (Accuracy dan Macro F1) per model."""
    sns.set_theme(style="whitegrid")
    melted = folds_df.melt(
        id_vars=["model", "fold"],
        value_vars=["accuracy", "f1_macro"],
        var_name="metric",
        value_name="score",
    )
    melted["metric"] = melted["metric"].map(
        {"accuracy": "Accuracy", "f1_macro": "Macro F1-score"}
    )

    fig, ax = plt.subplots(figsize=(12, 6.2))
    sns.boxplot(
        data=melted,
        x="model",
        y="score",
        hue="metric",
        order=model_order,
        palette={"Accuracy": "#2E86AB", "Macro F1-score": "#F39C12"},
        width=0.6,
        ax=ax,
    )
    ax.set_title(
        "Perbandingan Skor Stratified 5-Fold Cross-Validation Antar Model (Training Set)",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Model Non-ANN", fontsize=11)
    ax.set_ylabel("Skor CV", fontsize=11)
    plt.xticks(rotation=25, ha="right", fontsize=10)
    ax.legend(title="Metrik", loc="lower left")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_4_6_model_comparison_cv.png", dpi=300)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    X_train, _, y_train, _, _ = load_split_data()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = get_candidate_models(n_jobs=-1)

    summary_rows = []
    fold_rows = []

    for model_name, estimator in candidates.items():
        cv_res = cross_validate(
            estimator,
            X_train,
            y_train,
            cv=cv,
            scoring=SCORING,
            n_jobs=1,
            return_train_score=False,
        )

        row = {"model": model_name}
        for metric_key in ["accuracy", "precision_macro", "recall_macro", "f1_macro"]:
            scores = cv_res[f"test_{metric_key}"]
            mean_val = float(np.mean(scores))
            std_val = float(np.std(scores, ddof=1))
            row[f"{metric_key}_mean"] = round(mean_val, 6)
            row[f"{metric_key}_std"] = round(std_val, 6)
            row[f"{metric_key}_fmt"] = f"{mean_val:.4f} ± {std_val:.4f}"

        fit_mean = float(np.mean(cv_res["fit_time"]))
        fit_std = float(np.std(cv_res["fit_time"], ddof=1))
        score_mean = float(np.mean(cv_res["score_time"]))
        score_std = float(np.std(cv_res["score_time"], ddof=1))
        row["fit_time_s_mean"] = round(fit_mean, 4)
        row["fit_time_s_std"] = round(fit_std, 4)
        row["score_time_s_mean"] = round(score_mean, 4)
        row["score_time_s_std"] = round(score_std, 4)
        summary_rows.append(row)

        for fold_idx in range(5):
            fold_rows.append(
                {
                    "model": model_name,
                    "fold": fold_idx + 1,
                    "accuracy": round(float(cv_res["test_accuracy"][fold_idx]), 6),
                    "precision_macro": round(float(cv_res["test_precision_macro"][fold_idx]), 6),
                    "recall_macro": round(float(cv_res["test_recall_macro"][fold_idx]), 6),
                    "f1_macro": round(float(cv_res["test_f1_macro"][fold_idx]), 6),
                    "fit_time_s": round(float(cv_res["fit_time"][fold_idx]), 4),
                    "score_time_s": round(float(cv_res["score_time"][fold_idx]), 4),
                }
            )

    summary_df = pd.DataFrame(summary_rows).sort_values(
        by=["accuracy_mean", "f1_macro_mean", "accuracy_std"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    folds_df = pd.DataFrame(fold_rows)

    save_table(summary_df, "model_comparison", index=False)
    save_table(folds_df, "model_comparison_folds", index=False)

    # Buat versi ringkas khusus tabel laporan (mean ± std + waktu)
    report_table_df = summary_df[
        [
            "model",
            "accuracy_fmt",
            "precision_macro_fmt",
            "recall_macro_fmt",
            "f1_macro_fmt",
            "fit_time_s_mean",
            "score_time_s_mean",
        ]
    ].rename(
        columns={
            "model": "Model",
            "accuracy_fmt": "Accuracy",
            "precision_macro_fmt": "Precision (macro)",
            "recall_macro_fmt": "Recall (macro)",
            "f1_macro_fmt": "F1 (macro)",
            "fit_time_s_mean": "Fit Time (s)",
            "score_time_s_mean": "Predict Time (s)",
        }
    )
    save_table(report_table_df, "model_comparison_report", index=False)

    plot_cv_boxplot(folds_df, summary_df["model"].tolist())

    print("=== FASE 3: PERBANDINGAN MODEL (5-FOLD CV) SELESAI ===")
    print(report_table_df.to_string(index=False))


if __name__ == "__main__":
    main()
