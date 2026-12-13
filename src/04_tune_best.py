"""Fase 4: Hyperparameter tuning 2 model terbaik dengan Stratified 5-Fold CV."""

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from utils import (
    FIGURES_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    TABLES_DIR,
    get_candidate_models,
    load_split_data,
    save_table,
)


def get_search_spaces() -> dict[str, tuple[str, dict[str, list]]]:
    """Definisi search space hyperparameter untuk kandidat model non-ANN."""
    return {
        "Gaussian Naive Bayes": (
            "GridSearchCV",
            {
                "var_smoothing": [float(f"{v:.2e}") for v in np.logspace(-12, -2, 21)],
            },
        ),
        "Random Forest": (
            "GridSearchCV",
            {
                "n_estimators": [100, 200],
                "max_depth": [None, 10, 15],
                "min_samples_split": [2, 5],
                "min_samples_leaf": [1, 2],
                "max_features": ["sqrt", 3],
                "criterion": ["gini", "entropy"],
            },
        ),
        "XGBoost": (
            "GridSearchCV",
            {
                "n_estimators": [100, 200, 300],
                "max_depth": [3, 5, 7],
                "learning_rate": [0.05, 0.1, 0.2],
                "subsample": [0.8, 1.0],
                "colsample_bytree": [0.8, 1.0],
            },
        ),
        "Decision Tree": (
            "GridSearchCV",
            {
                "criterion": ["gini", "entropy"],
                "max_depth": [None, 8, 12, 16, 20],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
            },
        ),
        "SVM (RBF)": (
            "GridSearchCV",
            {
                "model__C": [0.1, 1.0, 10.0, 50.0, 100.0],
                "model__gamma": ["scale", "auto", 0.01, 0.1, 1.0],
            },
        ),
        "K-Nearest Neighbors": (
            "GridSearchCV",
            {
                "model__n_neighbors": [3, 5, 7, 9, 11, 15],
                "model__weights": ["uniform", "distance"],
                "model__p": [1, 2],
            },
        ),
        "Logistic Regression": (
            "GridSearchCV",
            {
                "model__C": [0.1, 1.0, 10.0, 50.0, 100.0],
            },
        ),
    }


def plot_tuning_comparison(tuning_df: pd.DataFrame) -> None:
    """Buat bar chart perbandingan CV accuracy sebelum vs sesudah tuning."""
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(tuning_df))
    width = 0.34

    bars_before = ax.bar(
        x - width / 2,
        tuning_df["cv_acc_before"],
        width,
        label="Sebelum Tuning",
        color="#7FB3D5",
        edgecolor="#1B4F72",
    )
    bars_after = ax.bar(
        x + width / 2,
        tuning_df["cv_acc_after"],
        width,
        label="Sesudah Tuning",
        color="#2E86AB",
        edgecolor="#1B4F72",
    )

    ax.set_title("Perbandingan CV Accuracy Sebelum vs Sesudah Hyperparameter Tuning", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(tuning_df["model"], fontsize=10)
    ax.set_ylabel("Stratified 5-Fold CV Accuracy", fontsize=10)
    min_val = min(tuning_df["cv_acc_before"].min(), tuning_df["cv_acc_after"].min())
    ax.set_ylim(max(0.9, min_val - 0.01), 1.003)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bars in [bars_before, bars_after]:
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.4f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_4_7_tuning_comparison.png", dpi=300)
    plt.close(fig)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    comp_path = TABLES_DIR / "model_comparison.csv"
    if not comp_path.exists():
        raise FileNotFoundError("Jalankan src/03_compare_models.py terlebih dahulu.")

    comp_df = pd.read_csv(comp_path)
    top2_rows = comp_df.head(2)
    top2_models = top2_rows["model"].tolist()

    X_train, _, y_train, _, _ = load_split_data()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    # Gunakan n_jobs=1 pada estimator agar paralelisasi dilakukan di level GridSearchCV (lebih cepat)
    candidates = get_candidate_models(n_jobs=1)
    search_spaces = get_search_spaces()

    search_space_rows = []
    tuning_rows = []
    fitted_best_estimators = {}

    for _, base_row in top2_rows.iterrows():
        model_name = base_row["model"]
        method_name, param_grid = search_spaces[model_name]

        for param_name, values in param_grid.items():
            search_space_rows.append(
                {
                    "model": model_name,
                    "method": method_name,
                    "parameter": param_name,
                    "values": json.dumps(values),
                    "n_values": len(values),
                }
            )

        grid = GridSearchCV(
            estimator=candidates[model_name],
            param_grid=param_grid,
            cv=cv,
            scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
            refit="accuracy",
            n_jobs=-1,
            return_train_score=False,
        )
        grid.fit(X_train, y_train)

        best_idx = grid.best_index_
        acc_after = float(grid.cv_results_["mean_test_accuracy"][best_idx])
        acc_after_std = float(grid.cv_results_["std_test_accuracy"][best_idx])
        f1_after = float(grid.cv_results_["mean_test_f1_macro"][best_idx])
        f1_after_std = float(grid.cv_results_["std_test_f1_macro"][best_idx])

        acc_before = float(base_row["accuracy_mean"])
        acc_before_std = float(base_row["accuracy_std"])
        f1_before = float(base_row["f1_macro_mean"])
        f1_before_std = float(base_row["f1_macro_std"])

        fitted_best_estimators[model_name] = {
            "estimator": grid.best_estimator_,
            "best_params": grid.best_params_,
            "cv_acc_after": acc_after,
            "cv_acc_after_std": acc_after_std,
            "cv_f1_after": f1_after,
            "cv_f1_after_std": f1_after_std,
            "cv_acc_before": acc_before,
        }

        tuning_rows.append(
            {
                "model": model_name,
                "method": method_name,
                "cv_acc_before": round(acc_before, 6),
                "cv_acc_before_fmt": f"{acc_before:.4f} ± {acc_before_std:.4f}",
                "cv_acc_after": round(acc_after, 6),
                "cv_acc_after_fmt": f"{acc_after:.4f} ± {acc_after_std:.4f}",
                "delta_acc": round(acc_after - acc_before, 6),
                "cv_f1_before_fmt": f"{f1_before:.4f} ± {f1_before_std:.4f}",
                "cv_f1_after": round(f1_after, 6),
                "cv_f1_after_fmt": f"{f1_after:.4f} ± {f1_after_std:.4f}",
                "best_params": json.dumps(grid.best_params_),
            }
        )

    search_space_df = pd.DataFrame(search_space_rows)
    tuning_df = pd.DataFrame(tuning_rows).sort_values(
        by=["cv_acc_after", "cv_f1_after"], ascending=[False, False]
    ).reset_index(drop=True)

    save_table(search_space_df, "tuning_search_space", index=False)
    save_table(tuning_df, "tuning_results", index=False)
    plot_tuning_comparison(tuning_df)

    # Pilih 1 model final terbaik berdasarkan skor CV setelah tuning
    winner_name = tuning_df.loc[0, "model"]
    winner_info = fitted_best_estimators[winner_name]
    joblib.dump(winner_info["estimator"], MODELS_DIR / "best_model.joblib")

    # Simpan juga runner-up sebagai pembanding interpretasi bila dibutuhkan
    if len(top2_models) > 1:
        runner_up_name = tuning_df.loc[1, "model"]
        joblib.dump(
            fitted_best_estimators[runner_up_name]["estimator"],
            MODELS_DIR / "runner_up_model.joblib",
        )

    best_meta = {
        "top2_candidates": top2_models,
        "selected_model": winner_name,
        "best_params": winner_info["best_params"],
        "cv_acc_before": round(winner_info["cv_acc_before"], 6),
        "cv_acc_after": round(winner_info["cv_acc_after"], 6),
        "cv_acc_after_std": round(winner_info["cv_acc_after_std"], 6),
        "cv_f1_after": round(winner_info["cv_f1_after"], 6),
        "cv_f1_after_std": round(winner_info["cv_f1_after_std"], 6),
    }
    (TABLES_DIR / "best_model_info.json").write_text(
        json.dumps(best_meta, indent=2), encoding="utf-8"
    )

    print("=== FASE 4: HYPERPARAMETER TUNING SELESAI ===")
    print(f"Top-2 model dari Fase 3 : {top2_models}")
    print(f"Model final terpilih    : {winner_name}")
    print(f"Best params             : {winner_info['best_params']}")
    print("\nRingkasan Tuning:")
    print(
        tuning_df[
            ["model", "cv_acc_before_fmt", "cv_acc_after_fmt", "delta_acc", "best_params"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
