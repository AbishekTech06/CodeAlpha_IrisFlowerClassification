"""Model training, cross-validation comparison, evaluation, and persistence module."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.data_preprocessing import (
    DEFAULT_DATASET_PATH,
    EXPECTED_SPECIES,
    FEATURE_COLUMNS,
    PROJECT_ROOT,
    RANDOM_STATE,
    TEST_SIZE,
    build_model_pipeline,
    create_train_test_split,
    load_iris_dataset,
    split_features_target,
)

DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
CV_FOLDS = 5


def get_candidate_models(random_state: int = RANDOM_STATE) -> dict[str, BaseEstimator]:
    """Return the five required classification estimators."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=random_state,
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(random_state=random_state),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=random_state,
        ),
        "Support Vector Machine": CalibratedClassifierCV(
            estimator=SVC(kernel="rbf", random_state=random_state),
            cv=3,
            ensemble=False,
        ),
    }


def evaluate_candidate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv_folds: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> tuple[list[dict[str, Any]], dict[str, Pipeline], dict[str, np.ndarray]]:
    """Run stratified CV on training data and evaluate fitted pipelines on test data."""
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "f1_macro": "f1_macro",
    }

    labels = list(EXPECTED_SPECIES)
    results: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    confusion_matrices: dict[str, np.ndarray] = {}

    for model_name, estimator in get_candidate_models(random_state=random_state).items():
        pipeline = build_model_pipeline(estimator)

        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=False,
        )

        # Fit strictly on training data before touching held-out test set
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        cm = confusion_matrix(y_test, y_pred, labels=labels)
        report_dict = classification_report(
            y_test,
            y_pred,
            labels=labels,
            output_dict=True,
            zero_division=0,
        )

        record: dict[str, Any] = {
            "model_name": model_name,
            "cv_folds": cv_folds,
            "cv_accuracy_mean": float(np.mean(cv_scores["test_accuracy"])),
            "cv_accuracy_std": float(np.std(cv_scores["test_accuracy"], ddof=1)),
            "cv_precision_macro_mean": float(np.mean(cv_scores["test_precision_macro"])),
            "cv_recall_macro_mean": float(np.mean(cv_scores["test_recall_macro"])),
            "cv_f1_macro_mean": float(np.mean(cv_scores["test_f1_macro"])),
            "cv_f1_macro_std": float(np.std(cv_scores["test_f1_macro"], ddof=1)),
            "cv_fold_accuracies": [float(v) for v in cv_scores["test_accuracy"]],
            "test_accuracy": float(accuracy_score(y_test, y_pred)),
            "test_precision_macro": float(
                precision_score(y_test, y_pred, average="macro", zero_division=0)
            ),
            "test_recall_macro": float(
                recall_score(y_test, y_pred, average="macro", zero_division=0)
            ),
            "test_f1_macro": float(
                f1_score(y_test, y_pred, average="macro", zero_division=0)
            ),
            "test_precision_weighted": float(
                precision_score(y_test, y_pred, average="weighted", zero_division=0)
            ),
            "test_recall_weighted": float(
                recall_score(y_test, y_pred, average="weighted", zero_division=0)
            ),
            "test_f1_weighted": float(
                f1_score(y_test, y_pred, average="weighted", zero_division=0)
            ),
            "classification_report": report_dict,
            "confusion_matrix": cm.tolist(),
        }

        results.append(record)
        fitted_pipelines[model_name] = pipeline
        confusion_matrices[model_name] = cm

    return results, fitted_pipelines, confusion_matrices


def select_best_model(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Select best model strictly using cross-validation metrics (no test peeking)."""
    if not results:
        raise ValueError("Cannot select best model from empty evaluation results.")

    return max(
        results,
        key=lambda item: (
            round(item["cv_f1_macro_mean"], 8),
            round(item["cv_accuracy_mean"], 8),
            -round(item["cv_accuracy_std"], 8),
        ),
    )


def plot_model_comparison(results: list[dict[str, Any]], output_path: Path) -> Path:
    """Plot grouped bar chart comparing CV and Test performance across all models."""
    sns.set_theme(style="whitegrid", context="notebook")
    df_plot = pd.DataFrame(results).sort_values("cv_f1_macro_mean", ascending=False)

    x = np.arange(len(df_plot))
    width = 0.26

    fig, ax = plt.subplots(figsize=(11, 6))
    bars_cv_acc = ax.bar(
        x - width,
        df_plot["cv_accuracy_mean"],
        width,
        yerr=df_plot["cv_accuracy_std"],
        capsize=4,
        label="5-Fold CV Accuracy",
        color="#264653",
    )
    bars_cv_f1 = ax.bar(
        x,
        df_plot["cv_f1_macro_mean"],
        width,
        yerr=df_plot["cv_f1_macro_std"],
        capsize=4,
        label="5-Fold CV Macro F1",
        color="#2a9d8f",
    )
    bars_test_acc = ax.bar(
        x + width,
        df_plot["test_accuracy"],
        width,
        label="Test Accuracy",
        color="#e76f51",
    )

    for bars, errs in (
        (bars_cv_acc, df_plot["cv_accuracy_std"].tolist()),
        (bars_cv_f1, df_plot["cv_f1_macro_std"].tolist()),
        (bars_test_acc, [0.0] * len(df_plot)),
    ):
        for bar, err in zip(bars, errs):
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                (bar.get_x() + bar.get_width() / 2.0, height + err),
                ha="center",
                va="bottom",
                fontsize=8,
                xytext=(0, 4),
                textcoords="offset points",
            )

    ax.set_title("Model Performance Comparison (Cross-Validation vs. Test Set)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(df_plot["model_name"], rotation=15, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0.5, 1.10)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_best_confusion_matrix(
    cm: np.ndarray,
    model_name: str,
    output_path: Path,
) -> Path:
    """Plot confusion matrix heatmap for the selected best model."""
    sns.set_theme(style="white", context="notebook")
    labels = [s.replace("Iris ", "") for s in EXPECTED_SPECIES]

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        linewidths=0.8,
        cbar_kws={"label": "Sample Count"},
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {model_name} (Test Set)", fontweight="bold")
    ax.set_xlabel("Predicted Species")
    ax.set_ylabel("Actual Species")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_all_confusion_matrices(
    confusion_matrices: dict[str, np.ndarray],
    results: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Plot confusion matrices for all five models in one comparison figure."""
    sns.set_theme(style="white", context="notebook")
    labels = [s.replace("Iris ", "") for s in EXPECTED_SPECIES]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes_flat = list(axes.flat)

    acc_lookup = {r["model_name"]: r["test_accuracy"] for r in results}
    for ax, (model_name, cm) in zip(axes_flat, confusion_matrices.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Greens",
            xticklabels=labels,
            yticklabels=labels,
            cbar=False,
            linewidths=0.6,
            ax=ax,
        )
        ax.set_title(f"{model_name}\nTest Acc: {acc_lookup[model_name]:.4f}", fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    axes_flat[-1].axis("off")
    fig.suptitle("Test Set Confusion Matrices Across All Five Models", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def train_and_evaluate(
    dataset_path: Path | str = DEFAULT_DATASET_PATH,
    models_dir: Path | str = DEFAULT_MODELS_DIR,
    results_dir: Path | str = DEFAULT_RESULTS_DIR,
    cv_folds: int = CV_FOLDS,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Run full training, CV model selection, evaluation, and artifact export."""
    models_out = Path(models_dir)
    results_out = Path(results_dir)
    models_out.mkdir(parents=True, exist_ok=True)
    results_out.mkdir(parents=True, exist_ok=True)

    df = load_iris_dataset(dataset_path)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = create_train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    results, fitted_pipelines, confusion_matrices = evaluate_candidate_models(
        X_train,
        y_train,
        X_test,
        y_test,
        cv_folds=cv_folds,
        random_state=random_state,
    )

    best_record = select_best_model(results)
    best_model_name = best_record["model_name"]
    best_pipeline = fitted_pipelines[best_model_name]

    # Save best model pipeline and metadata
    model_artifact_path = models_out / "best_iris_model.joblib"
    joblib.dump(best_pipeline, model_artifact_path)

    metadata = {
        "best_model_name": best_model_name,
        "selection_criterion": "Highest 5-fold stratified CV macro F1-score (tie-break: CV accuracy, lowest CV std)",
        "feature_columns": FEATURE_COLUMNS,
        "class_labels": list(EXPECTED_SPECIES),
        "random_state": random_state,
        "test_size": test_size,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "cv_folds": cv_folds,
        "best_model_cv_accuracy": best_record["cv_accuracy_mean"],
        "best_model_cv_f1_macro": best_record["cv_f1_macro_mean"],
        "best_model_test_accuracy": best_record["test_accuracy"],
        "best_model_test_precision_macro": best_record["test_precision_macro"],
        "best_model_test_recall_macro": best_record["test_recall_macro"],
        "best_model_test_f1_macro": best_record["test_f1_macro"],
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with (models_out / "model_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # Save tabular comparison CSV
    summary_rows = [
        {
            "Model": r["model_name"],
            "CV_Accuracy_Mean": round(r["cv_accuracy_mean"], 4),
            "CV_Accuracy_Std": round(r["cv_accuracy_std"], 4),
            "CV_Precision_Macro": round(r["cv_precision_macro_mean"], 4),
            "CV_Recall_Macro": round(r["cv_recall_macro_mean"], 4),
            "CV_F1_Macro": round(r["cv_f1_macro_mean"], 4),
            "Test_Accuracy": round(r["test_accuracy"], 4),
            "Test_Precision_Macro": round(r["test_precision_macro"], 4),
            "Test_Recall_Macro": round(r["test_recall_macro"], 4),
            "Test_F1_Macro": round(r["test_f1_macro"], 4),
        }
        for r in results
    ]
    comparison_df = pd.DataFrame(summary_rows).sort_values(
        by=["CV_F1_Macro", "CV_Accuracy_Mean"], ascending=False
    )
    comparison_df.to_csv(results_out / "model_comparison.csv", index=False)

    # Save best model classification report CSV
    report_df = pd.DataFrame(best_record["classification_report"]).T.round(4)
    report_df.to_csv(results_out / "best_model_classification_report.csv")

    # Save full machine-readable evaluation JSON
    evaluation_payload = {
        "metadata": metadata,
        "models": results,
    }
    with (results_out / "evaluation_results.json").open("w", encoding="utf-8") as f:
        json.dump(evaluation_payload, f, indent=2)

    # Generate evaluation charts
    comparison_plot = plot_model_comparison(results, results_out / "model_comparison.png")
    best_cm_plot = plot_best_confusion_matrix(
        confusion_matrices[best_model_name],
        best_model_name,
        results_out / "confusion_matrix_best_model.png",
    )
    all_cm_plot = plot_all_confusion_matrices(
        confusion_matrices,
        results,
        results_out / "confusion_matrices_all_models.png",
    )

    evaluation_payload["artifacts"] = {
        "model_path": str(model_artifact_path),
        "metadata_path": str(models_out / "model_metadata.json"),
        "comparison_csv": str(results_out / "model_comparison.csv"),
        "evaluation_json": str(results_out / "evaluation_results.json"),
        "classification_report_csv": str(results_out / "best_model_classification_report.csv"),
        "model_comparison_plot": str(comparison_plot),
        "best_confusion_matrix_plot": str(best_cm_plot),
        "all_confusion_matrices_plot": str(all_cm_plot),
    }
    return evaluation_payload


def main() -> None:
    """CLI entrypoint to train, compare, select, and evaluate models."""
    payload = train_and_evaluate()
    meta = payload["metadata"]
    print("Model Training & Evaluation Complete")
    print("=" * 45)
    print(f"Best Model (selected via {meta['cv_folds']}-fold CV): {meta['best_model_name']}")
    print(f"CV Accuracy:   {meta['best_model_cv_accuracy']:.4f}")
    print(f"CV Macro F1:   {meta['best_model_cv_f1_macro']:.4f}")
    print(f"Test Accuracy: {meta['best_model_test_accuracy']:.4f}")
    print(f"Test Macro F1: {meta['best_model_test_f1_macro']:.4f}")
    print("\nAll Models Comparison:")
    for record in payload["models"]:
        print(
            f"  - {record['model_name']:<24} | "
            f"CV Acc: {record['cv_accuracy_mean']:.4f} (+/- {record['cv_accuracy_std']:.4f}) | "
            f"Test Acc: {record['test_accuracy']:.4f} | "
            f"Test F1: {record['test_f1_macro']:.4f}"
        )


if __name__ == "__main__":
    main()
