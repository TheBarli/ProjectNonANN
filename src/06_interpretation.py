"""Fase 6: Interpretasi Model (Feature Importance, Permutation Importance, Ablation, dan Tree Rules)."""

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from utils import (
    FIGURES_DIR,
    MODELS_DIR,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TABLES_DIR,
    load_split_data,
    save_table,
)


def unwrap_estimator(model: object) -> object:
    """Ambil estimator inti bila model dibungkus dalam sklearn Pipeline."""
    if hasattr(model, "named_steps"):
        return list(model.named_steps.values())[-1]
    return model


def plot_feature_importances(perm_df: pd.DataFrame, imp_df: pd.DataFrame, best_name: str, imp_model_name: str) -> None:
    """Plot permutation importance dan impurity-based feature importance berdampingan."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))

    perm_sorted = perm_df.sort_values("importance_mean", ascending=True)
    axes[0].barh(
        perm_sorted["feature"],
        perm_sorted["importance_mean"],
        xerr=perm_sorted["importance_std"],
        color="#2E86AB",
        edgecolor="#1B4F72",
        capsize=4,
    )
    axes[0].set_title(f"Permutation Importance ({best_name})", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Penurunan Accuracy saat Fitur Diacak", fontsize=10)
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)

    imp_sorted = imp_df.sort_values("importance", ascending=True)
    axes[1].barh(
        imp_sorted["feature"],
        imp_sorted["importance"],
        color="#1ABC9C",
        edgecolor="#117864",
    )
    axes[1].set_title(f"Impurity-Based Feature Importance ({imp_model_name})", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Mean Decrease in Impurity", fontsize=10)
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)

    fig.suptitle("Analisis Pengaruh Fitur terhadap Klasifikasi Tanaman", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_4_10_feature_importance.png", dpi=300)
    plt.close(fig)


def plot_ablation(ablation_df: pd.DataFrame, model_name: str) -> None:
    """Plot hasil ablation study (penurunan accuracy per skenario)."""
    plot_df = ablation_df[ablation_df["scenario"] != "Semua fitur (baseline)"].copy()
    plot_df = plot_df.sort_values("test_drop", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 5.8))
    colors = ["#E74C3C" if d >= 0.05 else "#F39C12" if d >= 0.01 else "#5DADE2" for d in plot_df["test_drop"]]
    bars = ax.barh(plot_df["scenario"], plot_df["test_drop"] * 100.0, color=colors, edgecolor="#2C3E50")
    ax.set_title(f"Ablation Study: Penurunan Test Accuracy ({model_name})", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Penurunan Accuracy (persentase poin)", fontsize=10.5)
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    for bar in bars:
        w = bar.get_width()
        ax.annotate(
            f"{w:.2f}%",
            xy=(w, bar.get_y() + bar.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=9,
        )

    ax.set_xlim(0, max(plot_df["test_drop"].max() * 100.0 * 1.18, 1.0))
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_4_12_ablation_study.png", dpi=300)
    plt.close(fig)


def plot_interpretable_tree(X_train: pd.DataFrame, y_train: np.ndarray, class_names: list[str]) -> float:
    """Latih Decision Tree depth=3 untuk ilustrasi aturan klasifikasi yang interpretable."""
    tree = DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE)
    tree.fit(X_train, y_train)
    train_acc = float(accuracy_score(y_train, tree.predict(X_train)))

    fig, ax = plt.subplots(figsize=(22, 10))
    plot_tree(
        tree,
        feature_names=NUMERIC_FEATURES,
        class_names=class_names,
        filled=True,
        rounded=True,
        fontsize=9,
        proportion=False,
        ax=ax,
    )
    ax.set_title(
        f"Ilustrasi Aturan Decision Tree (max_depth=3, Train Accuracy={train_acc:.4f})",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_4_11_decision_tree_rules.png", dpi=300)
    plt.close(fig)

    rules_txt = export_text(tree, feature_names=NUMERIC_FEATURES)
    (TABLES_DIR / "decision_tree_rules.txt").write_text(rules_txt, encoding="utf-8")
    return train_acc


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    best_model_path = MODELS_DIR / "best_model.joblib"
    best_info_path = TABLES_DIR / "best_model_info.json"
    if not best_model_path.exists() or not best_info_path.exists():
        raise FileNotFoundError("Model terbaik belum ada. Jalankan src/04_tune_best.py terlebih dahulu.")

    best_model = joblib.load(best_model_path)
    best_info = json.loads(best_info_path.read_text(encoding="utf-8"))
    best_name = best_info["selected_model"]

    X_train, X_test, y_train, y_test, label_encoder = load_split_data()
    class_names = list(label_encoder.classes_)

    # 1. Permutation Importance pada model final (test set)
    perm_res = permutation_importance(
        best_model,
        X_test,
        y_test,
        n_repeats=30,
        random_state=RANDOM_STATE,
        scoring="accuracy",
        n_jobs=1,
    )
    perm_df = pd.DataFrame(
        {
            "feature": NUMERIC_FEATURES,
            "importance_mean": np.round(perm_res.importances_mean, 6),
            "importance_std": np.round(perm_res.importances_std, 6),
        }
    ).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    save_table(perm_df, "permutation_importance", index=False)

    # 2. Impurity-based Feature Importance
    core_best = unwrap_estimator(best_model)
    if hasattr(core_best, "feature_importances_"):
        imp_values = core_best.feature_importances_
        imp_model_name = best_name
    else:
        runner_up_path = MODELS_DIR / "runner_up_model.joblib"
        if runner_up_path.exists():
            runner_up = joblib.load(runner_up_path)
            core_runner = unwrap_estimator(runner_up)
            if hasattr(core_runner, "feature_importances_"):
                imp_values = core_runner.feature_importances_
                top2 = best_info.get("top2_candidates", [])
                imp_model_name = next((m for m in top2 if m != best_name), "Random Forest (Tuned)")
            else:
                from sklearn.ensemble import RandomForestClassifier

                rf_ref = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
                rf_ref.fit(X_train, y_train)
                imp_values = rf_ref.feature_importances_
                imp_model_name = "Random Forest (Referensi Tree)"
        else:
            from sklearn.ensemble import RandomForestClassifier

            rf_ref = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
            rf_ref.fit(X_train, y_train)
            imp_values = rf_ref.feature_importances_
            imp_model_name = "Random Forest (Referensi Tree)"

    imp_df = pd.DataFrame(
        {
            "feature": NUMERIC_FEATURES,
            "importance": np.round(imp_values, 6),
            "importance_pct": np.round(100.0 * np.asarray(imp_values), 2),
        }
    ).sort_values("importance", ascending=False).reset_index(drop=True)
    save_table(imp_df, "feature_importance_impurity", index=False)
    plot_feature_importances(perm_df, imp_df, best_name, imp_model_name)

    # 3. Ablation Study (drop satu fitur & drop kelompok hara vs iklim)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scenarios: list[tuple[str, list[str]]] = [("Semua fitur (baseline)", NUMERIC_FEATURES)]
    for feat in NUMERIC_FEATURES:
        scenarios.append((f"Tanpa {feat}", [c for c in NUMERIC_FEATURES if c != feat]))
    scenarios.append(("Tanpa hara tanah (N, P, K)", ["temperature", "humidity", "ph", "rainfall"]))
    scenarios.append(("Tanpa iklim & pH (temp, hum, ph, rain)", ["N", "P", "K"]))

    ablation_rows = []
    baseline_cv = None
    baseline_test = None

    for scenario_name, cols in scenarios:
        est = clone(best_model)
        cv_scores = cross_val_score(est, X_train[cols], y_train, cv=cv, scoring="accuracy", n_jobs=1)
        cv_mean = float(np.mean(cv_scores))
        cv_std = float(np.std(cv_scores, ddof=1))

        est_full = clone(best_model)
        est_full.fit(X_train[cols], y_train)
        test_acc = float(accuracy_score(y_test, est_full.predict(X_test[cols])))

        if baseline_cv is None:
            baseline_cv = cv_mean
            baseline_test = test_acc

        ablation_rows.append(
            {
                "scenario": scenario_name,
                "n_features": len(cols),
                "cv_accuracy_mean": round(cv_mean, 6),
                "cv_accuracy_std": round(cv_std, 6),
                "cv_drop": round(baseline_cv - cv_mean, 6),
                "test_accuracy": round(test_acc, 6),
                "test_drop": round(baseline_test - test_acc, 6),
                "test_drop_pct_pts": round(100.0 * (baseline_test - test_acc), 2),
            }
        )

    ablation_df = pd.DataFrame(ablation_rows)
    save_table(ablation_df, "ablation_results", index=False)
    plot_ablation(ablation_df, best_name)

    # 4. Visualisasi aturan Decision Tree (depth=3)
    tree_train_acc = plot_interpretable_tree(X_train, y_train, class_names)

    summary = {
        "best_model": best_name,
        "impurity_model_source": imp_model_name,
        "top_permutation_features": perm_df.head(3).to_dict(orient="records"),
        "top_impurity_features": imp_df.head(3).to_dict(orient="records"),
        "most_critical_single_drop": ablation_df[ablation_df["scenario"].str.startswith("Tanpa ") & (ablation_df["n_features"] == 6)]
        .sort_values("test_drop", ascending=False)
        .iloc[0]
        .to_dict(),
        "tree_depth3_train_accuracy": round(tree_train_acc, 6),
    }
    (TABLES_DIR / "interpretation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("=== FASE 6: INTERPRETASI MODEL SELESAI ===")
    print(f"Model utama          : {best_name}")
    print(f"Sumber Impurity Imp. : {imp_model_name}")
    print("\nPermutation Importance (Test Set):")
    print(perm_df.to_string(index=False))
    print("\nImpurity-Based Feature Importance:")
    print(imp_df.to_string(index=False))
    print("\nAblation Study:")
    print(
        ablation_df[["scenario", "cv_accuracy_mean", "test_accuracy", "test_drop_pct_pts"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
