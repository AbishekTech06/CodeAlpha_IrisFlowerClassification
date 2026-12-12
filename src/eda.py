"""Exploratory Data Analysis (EDA) module for the Iris flower dataset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data_preprocessing import (
    DEFAULT_DATASET_PATH,
    EXPECTED_SPECIES,
    FEATURE_COLUMNS,
    FEATURE_DISPLAY_NAMES,
    PROJECT_ROOT,
    TARGET_COLUMN,
    load_iris_dataset,
    validate_dataset,
)

DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"

SPECIES_PALETTE: dict[str, str] = {
    "Iris Setosa": "#2a9d8f",
    "Iris Versicolor": "#e9c46a",
    "Iris Virginica": "#e76f51",
}


def _configure_plot_style() -> None:
    """Apply consistent Seaborn and Matplotlib styling for publication-ready plots."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["axes.titleweight"] = "bold"


def generate_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute dataset overview, descriptive stats, missing values, and correlations."""
    validation = validate_dataset(df, strict=True)
    numeric_df = df[FEATURE_COLUMNS]
    overall_stats = numeric_df.describe().T.round(4)

    species_stats: dict[str, dict[str, dict[str, float]]] = {}
    for species in EXPECTED_SPECIES:
        subset = df[df[TARGET_COLUMN] == species][FEATURE_COLUMNS]
        species_stats[species] = subset.describe().T.round(4).to_dict(orient="index")

    corr_matrix = numeric_df.corr().round(4)

    summary: dict[str, Any] = {
        "overview": {
            "n_samples": validation["n_rows"],
            "n_features": len(FEATURE_COLUMNS),
            "feature_columns": FEATURE_COLUMNS,
            "target_column": TARGET_COLUMN,
            "species_classes": list(EXPECTED_SPECIES),
            "dtypes": validation["dtypes"],
        },
        "missing_values": validation["missing_values"],
        "total_missing_values": validation["total_missing_values"],
        "duplicate_rows_including_id": validation["duplicate_rows_including_id"],
        "duplicate_measurement_rows": validation["duplicate_measurement_rows"],
        "species_distribution": validation["class_distribution"],
        "statistical_summary": overall_stats.to_dict(orient="index"),
        "species_statistical_summary": species_stats,
        "correlation_matrix": corr_matrix.to_dict(orient="index"),
    }
    return summary


def plot_species_distribution(df: pd.DataFrame, output_path: Path) -> Path:
    """Plot class counts and percentages across the three Iris species."""
    _configure_plot_style()
    fig, ax = plt.subplots(figsize=(8, 5))

    order = list(EXPECTED_SPECIES)
    sns.countplot(
        data=df,
        x=TARGET_COLUMN,
        hue=TARGET_COLUMN,
        order=order,
        palette=SPECIES_PALETTE,
        legend=False,
        ax=ax,
    )

    total = len(df)
    for patch in ax.patches:
        count = int(patch.get_height())
        pct = (count / total) * 100
        ax.annotate(
            f"{count} ({pct:.1f}%)",
            (patch.get_x() + patch.get_width() / 2.0, count),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            xytext=(0, 4),
            textcoords="offset points",
        )

    ax.set_title("Iris Species Class Distribution (n = 150)")
    ax.set_xlabel("Species")
    ax.set_ylabel("Sample Count")
    ax.set_ylim(0, max(df[TARGET_COLUMN].value_counts()) * 1.18)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_missing_value_analysis(df: pd.DataFrame, output_path: Path) -> Path:
    """Visualize missing value counts per column across the dataset."""
    _configure_plot_style()
    missing_counts = df.isna().sum()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(
        missing_counts.index,
        missing_counts.values,
        color="#457b9d",
        edgecolor="#1d3557",
    )

    for bar, count in zip(bars, missing_counts.values):
        ax.annotate(
            f"{int(count)} missing",
            (bar.get_x() + bar.get_width() / 2.0, count),
            ha="center",
            va="bottom",
            fontsize=9,
            xytext=(0, 4),
            textcoords="offset points",
        )

    ax.set_title("Missing Value Audit Across Dataset Columns")
    ax.set_xlabel("Column")
    ax.set_ylabel("Missing Value Count")
    ax.set_ylim(0, max(1, int(missing_counts.max()) + 1))
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_correlation_heatmap(df: pd.DataFrame, output_path: Path) -> Path:
    """Plot Pearson correlation heatmap across all four Iris numerical features."""
    _configure_plot_style()
    corr = df[FEATURE_COLUMNS].rename(columns=FEATURE_DISPLAY_NAMES).corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".3f",
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.85, "label": "Pearson Correlation"},
        ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap")
    plt.xticks(rotation=25, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_pairplot(df: pd.DataFrame, output_path: Path) -> Path:
    """Generate a Seaborn pairplot across all features colored by Iris species."""
    _configure_plot_style()
    plot_df = df[[*FEATURE_COLUMNS, TARGET_COLUMN]].rename(columns=FEATURE_DISPLAY_NAMES)
    grid = sns.pairplot(
        plot_df,
        hue=TARGET_COLUMN,
        hue_order=list(EXPECTED_SPECIES),
        palette=SPECIES_PALETTE,
        diag_kind="kde",
        markers=["o", "s", "D"],
        plot_kws={"alpha": 0.8, "s": 45, "edgecolor": "white", "linewidth": 0.5},
    )
    grid.fig.suptitle("Iris Feature Pairplot by Species", y=1.02, fontweight="bold")
    grid.savefig(output_path, bbox_inches="tight")
    plt.close(grid.fig)
    return output_path


def plot_sepal_petal_comparison(df: pd.DataFrame, output_path: Path) -> Path:
    """Create side-by-side scatter plots comparing Sepal and Petal dimensions."""
    _configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    comparisons = [
        ("SepalLengthCm", "SepalWidthCm", "Sepal Length vs Sepal Width"),
        ("PetalLengthCm", "PetalWidthCm", "Petal Length vs Petal Width"),
    ]

    for ax, (x_col, y_col, title) in zip(axes, comparisons):
        sns.scatterplot(
            data=df,
            x=x_col,
            y=y_col,
            hue=TARGET_COLUMN,
            hue_order=list(EXPECTED_SPECIES),
            style=TARGET_COLUMN,
            palette=SPECIES_PALETTE,
            s=75,
            alpha=0.88,
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel(FEATURE_DISPLAY_NAMES[x_col])
        ax.set_ylabel(FEATURE_DISPLAY_NAMES[y_col])
        ax.legend(title="Species", frameon=True)

    fig.suptitle("Sepal and Petal Feature Space Comparison", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_feature_distributions(df: pd.DataFrame, output_path: Path) -> Path:
    """Plot histogram + KDE distributions per feature grouped by species."""
    _configure_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    for ax, col in zip(axes.flat, FEATURE_COLUMNS):
        sns.histplot(
            data=df,
            x=col,
            hue=TARGET_COLUMN,
            hue_order=list(EXPECTED_SPECIES),
            palette=SPECIES_PALETTE,
            kde=True,
            element="step",
            stat="count",
            alpha=0.35,
            ax=ax,
        )
        ax.set_title(f"Distribution of {FEATURE_DISPLAY_NAMES[col]}")
        ax.set_xlabel(FEATURE_DISPLAY_NAMES[col])
        ax.set_ylabel("Count")

    fig.suptitle("Feature Distributions by Iris Species", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_feature_boxplots(df: pd.DataFrame, output_path: Path) -> Path:
    """Plot boxplots across species to highlight spread, medians, and separation."""
    _configure_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    for ax, col in zip(axes.flat, FEATURE_COLUMNS):
        sns.boxplot(
            data=df,
            x=TARGET_COLUMN,
            y=col,
            hue=TARGET_COLUMN,
            order=list(EXPECTED_SPECIES),
            palette=SPECIES_PALETTE,
            legend=False,
            ax=ax,
        )
        ax.set_title(f"{FEATURE_DISPLAY_NAMES[col]} by Species")
        ax.set_xlabel("Species")
        ax.set_ylabel(FEATURE_DISPLAY_NAMES[col])

    fig.suptitle("Feature Boxplots Across Iris Species", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_eda(
    dataset_path: Path | str = DEFAULT_DATASET_PATH,
    results_dir: Path | str = DEFAULT_RESULTS_DIR,
) -> dict[str, Any]:
    """Execute full EDA pipeline, saving summaries and charts to results_dir."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_iris_dataset(dataset_path)
    summary = generate_eda_summary(df)

    # Save tabular and JSON summaries
    stats_df = pd.DataFrame.from_dict(summary["statistical_summary"], orient="index")
    stats_df.index.name = "Feature"
    stats_df.to_csv(out_dir / "statistical_summary.csv")

    with (out_dir / "eda_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    generated_plots = [
        str(plot_species_distribution(df, out_dir / "species_distribution.png")),
        str(plot_missing_value_analysis(df, out_dir / "missing_values_analysis.png")),
        str(plot_correlation_heatmap(df, out_dir / "correlation_heatmap.png")),
        str(plot_pairplot(df, out_dir / "pairplot.png")),
        str(plot_sepal_petal_comparison(df, out_dir / "sepal_petal_comparison.png")),
        str(plot_feature_distributions(df, out_dir / "feature_distributions.png")),
        str(plot_feature_boxplots(df, out_dir / "feature_boxplots.png")),
    ]
    summary["generated_plots"] = generated_plots
    return summary


def main() -> None:
    """CLI entrypoint for Exploratory Data Analysis."""
    summary = run_eda()
    overview = summary["overview"]
    print("Exploratory Data Analysis Complete")
    print("=" * 40)
    print(f"Samples: {overview['n_samples']} | Features: {overview['n_features']}")
    print(f"Missing Values: {summary['total_missing_values']}")
    print(f"Duplicate Measurements: {summary['duplicate_measurement_rows']}")
    print(f"Species Distribution: {summary['species_distribution']}")
    print(f"Generated {len(summary['generated_plots'])} EDA plots in {DEFAULT_RESULTS_DIR}")


if __name__ == "__main__":
    main()
