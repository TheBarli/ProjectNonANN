"""Fase 1: Exploratory Data Analysis (EDA) untuk dataset Crop Recommendation."""

import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from utils import (
    DATA_PATH,
    FIGURES_DIR,
    NUMERIC_FEATURES,
    TABLES_DIR,
    TARGET_COL,
    save_table,
)


def compute_iqr_outliers(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Hitung jumlah dan persentase outlier menggunakan metode IQR (1.5 * IQR)."""
    rows = []
    n_total = len(df)
    for col in features:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        mask = (df[col] < lower_bound) | (df[col] > upper_bound)
        count = int(mask.sum())
        rows.append(
            {
                "feature": col,
                "q1": round(float(q1), 4),
                "q3": round(float(q3), 4),
                "iqr": round(float(iqr), 4),
                "lower_bound": round(float(lower_bound), 4),
                "upper_bound": round(float(upper_bound), 4),
                "outlier_count": count,
                "outlier_pct": round(100.0 * count / n_total, 2),
            }
        )
    return pd.DataFrame(rows)


def plot_class_distribution(df: pd.DataFrame) -> None:
    """Buat bar chart distribusi jumlah sampel per kelas tanaman."""
    counts = df[TARGET_COL].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(counts.index, counts.values, color="#2E86AB", edgecolor="#1B4F72")
    ax.set_title("Distribusi Jumlah Sampel per Kelas Tanaman", fontsize=13, fontweight="bold")
    ax.set_xlabel("Jenis Tanaman (Label)", fontsize=11)
    ax.set_ylabel("Jumlah Sampel", fontsize=11)
    ax.set_ylim(0, counts.max() * 1.15)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{int(height)}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_4_1_class_distribution.png", dpi=300)
    plt.close(fig)


def plot_feature_histograms(df: pd.DataFrame) -> None:
    """Buat histogram dan kurva KDE untuk setiap fitur numerik."""
    fig, axes = plt.subplots(3, 3, figsize=(14, 11))
    axes_flat = axes.flatten()
    for idx, col in enumerate(NUMERIC_FEATURES):
        ax = axes_flat[idx]
        sns.histplot(df[col], kde=True, bins=25, ax=ax, color="#2E86AB", edgecolor="white")
        ax.set_title(f"Distribusi Fitur {col}", fontsize=11, fontweight="bold")
        ax.set_xlabel(col, fontsize=10)
        ax.set_ylabel("Frekuensi", fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.3)

    # Sembunyikan subplot kosong (7 fitur pada grid 3x3)
    for idx in range(len(NUMERIC_FEATURES), len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle("Distribusi Histogram Fitur Input Dataset", fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_4_2_feature_histograms.png", dpi=300)
    plt.close(fig)


def plot_boxplots_per_crop(
    df: pd.DataFrame, features: list[str], filename: str, title: str
) -> None:
    """Buat boxplot fitur per kelas tanaman secara vertikal agar label terbaca jelas."""
    order = sorted(df[TARGET_COL].unique())
    n_feats = len(features)
    fig, axes = plt.subplots(n_feats, 1, figsize=(14, 4.2 * n_feats), sharex=True)
    if n_feats == 1:
        axes = [axes]

    for ax, col in zip(axes, features):
        sns.boxplot(
            data=df,
            x=TARGET_COL,
            y=col,
            order=order,
            ax=ax,
            color="#5DADE2",
            fliersize=3,
        )
        ax.set_title(f"Sebaran {col} per Jenis Tanaman", fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(col, fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    axes[-1].set_xlabel("Jenis Tanaman", fontsize=11)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.995)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=300)
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame) -> pd.DataFrame:
    """Buat correlation heatmap Pearson antar fitur numerik dan kembalikan matriks korelasi."""
    corr = df[NUMERIC_FEATURES].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".3f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Matriks Korelasi Pearson Fitur Numerik", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_4_5_correlation_heatmap.png", dpi=300)
    plt.close(fig)
    return corr


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan di: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    # 1. Verifikasi kolom dan ringkasan struktur data
    expected_cols = NUMERIC_FEATURES + [TARGET_COL]
    missing_cols = [c for c in expected_cols if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in expected_cols]
    if missing_cols or extra_cols:
        raise ValueError(
            f"Kolom tidak sesuai ekspektasi. Missing: {missing_cols}, Extra: {extra_cols}"
        )

    n_rows, n_cols = df.shape
    missing_per_col = df.isna().sum().to_dict()
    total_missing = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    n_classes = int(df[TARGET_COL].nunique())
    class_counts = df[TARGET_COL].value_counts().sort_index()

    quality_df = pd.DataFrame(
        [
            {
                "column": col,
                "dtype": str(df[col].dtype),
                "non_null_count": int(df[col].notna().sum()),
                "missing_count": int(df[col].isna().sum()),
                "n_unique": int(df[col].nunique()),
            }
            for col in df.columns
        ]
    )
    save_table(quality_df, "dataset_schema_quality", index=False)

    class_dist_df = pd.DataFrame(
        {
            "crop_label": class_counts.index,
            "count": class_counts.values,
            "percentage": np.round(100.0 * class_counts.values / n_rows, 2),
        }
    )
    save_table(class_dist_df, "class_distribution", index=False)

    # 2. Statistik deskriptif per fitur
    desc_df = df[NUMERIC_FEATURES].describe().T
    desc_df["median"] = df[NUMERIC_FEATURES].median()
    desc_df["skewness"] = df[NUMERIC_FEATURES].skew()
    desc_df = desc_df[
        ["count", "mean", "std", "min", "25%", "50%", "median", "75%", "max", "skewness"]
    ].round(4)
    desc_df.index.name = "feature"
    save_table(desc_df, "descriptive_stats", index=True)

    # 3. Deteksi outlier IQR
    outlier_df = compute_iqr_outliers(df, NUMERIC_FEATURES)
    save_table(outlier_df, "outlier_iqr_summary", index=False)

    # 4. Visualisasi EDA (5 figure, 300 dpi)
    sns.set_theme(style="whitegrid")
    plot_class_distribution(df)
    plot_feature_histograms(df)
    plot_boxplots_per_crop(
        df,
        ["N", "P", "K"],
        "fig_4_3_boxplot_npk_by_crop.png",
        "Sebaran Kandungan Hara Tanah (N, P, K) per Jenis Tanaman",
    )
    plot_boxplots_per_crop(
        df,
        ["temperature", "humidity", "ph", "rainfall"],
        "fig_4_4_boxplot_climate_ph_by_crop.png",
        "Sebaran Kondisi Iklim dan pH Tanah per Jenis Tanaman",
    )
    corr_df = plot_correlation_heatmap(df)
    save_table(corr_df.round(4), "feature_correlation_matrix", index=True)

    summary = {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "total_missing": total_missing,
        "missing_per_col": {k: int(v) for k, v in missing_per_col.items()},
        "duplicate_rows": duplicate_rows,
        "n_classes": n_classes,
        "min_class_count": int(class_counts.min()),
        "max_class_count": int(class_counts.max()),
    }
    (TABLES_DIR / "eda_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("=== FASE 1: EDA SELESAI ===")
    print(f"Shape           : {n_rows} baris x {n_cols} kolom")
    print(f"Missing values  : {total_missing}")
    print(f"Duplicate rows  : {duplicate_rows}")
    print(f"Jumlah kelas    : {n_classes} (min={class_counts.min()}, max={class_counts.max()})")
    print("\nRingkasan Outlier IQR:")
    print(outlier_df[["feature", "outlier_count", "outlier_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
