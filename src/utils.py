"""Utilitas bersama untuk pipeline proyek Crop Recommendation (Non-ANN)."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "raw" / "Crop_recommendation.csv"
OUTPUTS_DIR = ROOT_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"
MODELS_DIR = OUTPUTS_DIR / "models"

NUMERIC_FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET_COL = "label"
RANDOM_STATE = 42


def dataframe_to_markdown(df: pd.DataFrame, index: bool = True) -> str:
    """Konversi DataFrame ke tabel Markdown tanpa bergantung pada paket eksternal."""
    work_df = df.reset_index() if index else df.copy()
    headers = [str(col) for col in work_df.columns]
    rows = [
        [str(val) for val in row]
        for row in work_df.itertuples(index=False, name=None)
    ]

    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            if len(cell) > widths[i]:
                widths[i] = len(cell)

    header_line = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    sep_line = "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |"
    body_lines = [
        "| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |"
        for row in rows
    ]
    return "\n".join([header_line, sep_line, *body_lines])


def save_table(df: pd.DataFrame, base_name: str, index: bool = True) -> None:
    """Simpan DataFrame sebagai file CSV dan Markdown di outputs/tables/."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = TABLES_DIR / f"{base_name}.csv"
    md_path = TABLES_DIR / f"{base_name}.md"
    df.to_csv(csv_path, index=index)
    md_path.write_text(dataframe_to_markdown(df, index=index) + "\n", encoding="utf-8")


def load_split_data() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, LabelEncoder]:
    """Muat dataset dan indeks train/test yang dihasilkan pada Fase 2."""
    split_path = TABLES_DIR / "split_indices.csv"
    encoder_path = MODELS_DIR / "label_encoder.joblib"
    if not split_path.exists() or not encoder_path.exists():
        raise FileNotFoundError(
            "Artefak Fase 2 tidak ditemukan. Jalankan src/02_preprocess_split.py terlebih dahulu."
        )

    df = pd.read_csv(DATA_PATH)
    split_df = pd.read_csv(split_path)
    label_encoder: LabelEncoder = joblib.load(encoder_path)

    if len(df) != len(split_df):
        raise ValueError("Jumlah baris dataset tidak cocok dengan split_indices.csv.")

    train_mask = split_df["split"].values == "train"
    test_mask = split_df["split"].values == "test"

    X_train = df.loc[train_mask, NUMERIC_FEATURES].reset_index(drop=True)
    X_test = df.loc[test_mask, NUMERIC_FEATURES].reset_index(drop=True)
    y_train = split_df.loc[train_mask, "label_encoded"].to_numpy(dtype=int)
    y_test = split_df.loc[test_mask, "label_encoded"].to_numpy(dtype=int)
    return X_train, X_test, y_train, y_test, label_encoder


def get_candidate_models(n_jobs: int = -1) -> dict[str, object]:
    """Bangun 7 model klasifikasi non-ANN dengan feature scaling di dalam Pipeline."""
    return {
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=n_jobs),
        "Gaussian Naive Bayes": GaussianNB(),
        "K-Nearest Neighbors": Pipeline(
            [("scaler", StandardScaler()), ("model", KNeighborsClassifier())]
        ),
        "SVM (RBF)": Pipeline(
            [("scaler", StandardScaler()), ("model", SVC(kernel="rbf", random_state=RANDOM_STATE))]
        ),
        "XGBoost": XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric="mlogloss",
            n_jobs=n_jobs,
        ),
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
            ]
        ),
    }
