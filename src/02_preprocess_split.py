"""Fase 2: Preprocessing (Label Encoding, Stratified Split 80/20, dan Verifikasi Pipeline Scaling)."""

import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from utils import (
    DATA_PATH,
    MODELS_DIR,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TABLES_DIR,
    TARGET_COL,
    save_table,
)


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan di: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    X = df[NUMERIC_FEATURES].copy()
    y_raw = df[TARGET_COL].copy()

    # 1. Encode target label dengan LabelEncoder
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y_raw)
    joblib.dump(label_encoder, MODELS_DIR / "label_encoder.joblib")

    # 2. Stratified hold-out split 80/20 dengan random_state=42
    indices = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y_encoded,
    )
    train_idx = np.sort(train_idx)
    test_idx = np.sort(test_idx)

    # Pastikan tidak ada irisan indeks train dan test
    overlap = np.intersect1d(train_idx, test_idx)
    if len(overlap) != 0:
        raise RuntimeError(f"Terdapat {len(overlap)} indeks tumpang tindih antara train dan test!")

    # Simpan indeks split agar konsisten di Fase 3 sampai Fase 6
    split_labels = np.array(["train" if i in set(train_idx) else "test" for i in indices])
    split_df = pd.DataFrame(
        {
            "row_index": indices,
            "split": split_labels,
            "label": y_raw.values,
            "label_encoded": y_encoded,
        }
    )
    split_df.to_csv(TABLES_DIR / "split_indices.csv", index=False)

    # Simpan mapping label beserta distribusi jumlah train & test per kelas
    train_counts = pd.Series(y_encoded[train_idx]).value_counts()
    test_counts = pd.Series(y_encoded[test_idx]).value_counts()
    total_counts = pd.Series(y_encoded).value_counts()

    mapping_rows = []
    for encoded_id, class_name in enumerate(label_encoder.classes_):
        mapping_rows.append(
            {
                "encoded_id": int(encoded_id),
                "label": class_name,
                "total_count": int(total_counts.get(encoded_id, 0)),
                "train_count": int(train_counts.get(encoded_id, 0)),
                "test_count": int(test_counts.get(encoded_id, 0)),
            }
        )
    mapping_df = pd.DataFrame(mapping_rows)
    save_table(mapping_df, "label_mapping", index=False)

    # Ringkasan split
    split_summary_df = pd.DataFrame(
        [
            {
                "subset": "train",
                "n_samples": int(len(train_idx)),
                "proportion_pct": round(100.0 * len(train_idx) / len(df), 2),
                "n_classes": int(len(np.unique(y_encoded[train_idx]))),
            },
            {
                "subset": "test",
                "n_samples": int(len(test_idx)),
                "proportion_pct": round(100.0 * len(test_idx) / len(df), 2),
                "n_classes": int(len(np.unique(y_encoded[test_idx]))),
            },
            {
                "subset": "total",
                "n_samples": int(len(df)),
                "proportion_pct": 100.0,
                "n_classes": int(len(label_encoder.classes_)),
            },
        ]
    )
    save_table(split_summary_df, "split_summary", index=False)

    # 3. Verifikasi Pipeline StandardScaler (fit hanya pada data training, tanpa leakage)
    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    scaler_pipe = Pipeline([("scaler", StandardScaler())])
    X_train_scaled = scaler_pipe.fit_transform(X_train)
    X_test_scaled = scaler_pipe.transform(X_test)

    scaler: StandardScaler = scaler_pipe.named_steps["scaler"]
    scaler_stats_df = pd.DataFrame(
        {
            "feature": NUMERIC_FEATURES,
            "train_mean": np.round(scaler.mean_, 4),
            "train_std": np.round(scaler.scale_, 4),
            "scaled_train_mean": np.round(X_train_scaled.mean(axis=0), 6),
            "scaled_train_std": np.round(X_train_scaled.std(axis=0), 6),
            "scaled_test_mean": np.round(X_test_scaled.mean(axis=0), 4),
            "scaled_test_std": np.round(X_test_scaled.std(axis=0), 4),
        }
    )
    save_table(scaler_stats_df, "train_scaler_stats", index=False)

    meta = {
        "random_state": RANDOM_STATE,
        "test_size": 0.20,
        "n_total": int(len(df)),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "n_classes": int(len(label_encoder.classes_)),
        "scaled_models": ["KNN", "SVM (RBF)", "Logistic Regression"],
        "unscaled_models": ["Decision Tree", "Random Forest", "Gaussian Naive Bayes", "XGBoost"],
    }
    (TABLES_DIR / "preprocess_summary.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )

    print("=== FASE 2: PREPROCESSING & SPLIT SELESAI ===")
    print(f"Total sampel : {len(df)} | Train: {len(train_idx)} | Test: {len(test_idx)}")
    print(f"Jumlah kelas : {len(label_encoder.classes_)}")
    print("\nStatistik StandardScaler (fit pada data training saja):")
    print(scaler_stats_df[["feature", "train_mean", "train_std"]].to_string(index=False))


if __name__ == "__main__":
    main()
