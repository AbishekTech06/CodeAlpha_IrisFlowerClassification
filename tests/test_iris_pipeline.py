"""Comprehensive automated tests for preprocessing, EDA, training, and prediction."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from src.data_preprocessing import (
    DEFAULT_DATASET_PATH,
    EXPECTED_SPECIES,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_model_pipeline,
    create_train_test_split,
    load_iris_dataset,
    split_features_target,
    validate_dataset,
)
from src.eda import run_eda
from src.predict import IrisPredictor, predict_iris_species, validate_iris_measurements
from src.train_model import (
    get_candidate_models,
    select_best_model,
    train_and_evaluate,
)


def test_dataset_exists_and_is_valid() -> None:
    """Verify local Iris.csv has 150 samples, 3 balanced species, and zero missing values."""
    assert DEFAULT_DATASET_PATH.exists()
    df = load_iris_dataset(DEFAULT_DATASET_PATH)
    report = validate_dataset(df, strict=True)

    assert report["is_valid"] is True
    assert report["n_rows"] == 150
    assert report["total_missing_values"] == 0
    assert report["is_balanced"] is True
    assert report["class_distribution"] == {
        "Iris Setosa": 50,
        "Iris Versicolor": 50,
        "Iris Virginica": 50,
    }


def test_validate_dataset_rejects_missing_values_and_bad_species() -> None:
    """Ensure validation fails cleanly on corrupted datasets."""
    df = load_iris_dataset(DEFAULT_DATASET_PATH)

    corrupted_na = df.copy()
    corrupted_na.loc[0, "SepalLengthCm"] = None
    with pytest.raises(ValueError, match="missing value"):
        validate_dataset(corrupted_na, strict=True)

    corrupted_species = df.copy()
    corrupted_species.loc[0, TARGET_COLUMN] = "Iris Unknown"
    with pytest.raises(ValueError, match="Unexpected species"):
        validate_dataset(corrupted_species, strict=True)

    corrupted_negative = df.copy()
    corrupted_negative.loc[0, "PetalWidthCm"] = -0.5
    with pytest.raises(ValueError, match="strictly positive"):
        validate_dataset(corrupted_negative, strict=True)


def test_stratified_split_and_leak_free_pipeline() -> None:
    """Verify 80/20 stratified split and StandardScaler placement inside Pipeline."""
    df = load_iris_dataset(DEFAULT_DATASET_PATH)
    X, y = split_features_target(df)

    assert list(X.columns) == FEATURE_COLUMNS
    assert "Id" not in X.columns

    X_train, X_test, y_train, y_test = create_train_test_split(X, y)
    assert len(X_train) == 120
    assert len(X_test) == 30
    assert y_train.value_counts().to_dict() == {sp: 40 for sp in EXPECTED_SPECIES}
    assert y_test.value_counts().to_dict() == {sp: 10 for sp in EXPECTED_SPECIES}

    models = get_candidate_models()
    assert set(models.keys()) == {
        "Logistic Regression",
        "K-Nearest Neighbors",
        "Decision Tree",
        "Random Forest",
        "Support Vector Machine",
    }

    pipeline = build_model_pipeline(models["Logistic Regression"])
    assert list(pipeline.named_steps.keys()) == ["scaler", "classifier"]
    pipeline.fit(X_train, y_train)
    # Scaler must be fitted strictly on 120 training samples
    assert pipeline.named_steps["scaler"].n_samples_seen_ == 120


def test_select_best_model_uses_cv_metrics() -> None:
    """Verify model selection picks highest CV F1/accuracy rather than hardcoding."""
    mock_results = [
        {"model_name": "Model A", "cv_f1_macro_mean": 0.91, "cv_accuracy_mean": 0.91, "cv_accuracy_std": 0.03},
        {"model_name": "Model B", "cv_f1_macro_mean": 0.97, "cv_accuracy_mean": 0.97, "cv_accuracy_std": 0.02},
        {"model_name": "Model C", "cv_f1_macro_mean": 0.97, "cv_accuracy_mean": 0.97, "cv_accuracy_std": 0.05},
    ]
    winner = select_best_model(mock_results)
    assert winner["model_name"] == "Model B"


def test_eda_generates_expected_outputs(tmp_path: Path) -> None:
    """Run EDA into temporary directory and verify JSON, CSV, and PNG outputs."""
    summary = run_eda(DEFAULT_DATASET_PATH, results_dir=tmp_path)

    assert summary["overview"]["n_samples"] == 150
    expected_files = [
        "statistical_summary.csv",
        "eda_summary.json",
        "species_distribution.png",
        "missing_values_analysis.png",
        "correlation_heatmap.png",
        "pairplot.png",
        "sepal_petal_comparison.png",
        "feature_distributions.png",
        "feature_boxplots.png",
    ]
    for filename in expected_files:
        file_path = tmp_path / filename
        assert file_path.exists(), f"Missing EDA artifact: {filename}"
        assert file_path.stat().st_size > 0


def test_full_training_and_prediction_roundtrip(tmp_path: Path) -> None:
    """Run complete training pipeline into temp dirs and validate saved artifacts & inference."""
    models_dir = tmp_path / "models"
    results_dir = tmp_path / "results"

    payload = train_and_evaluate(
        dataset_path=DEFAULT_DATASET_PATH,
        models_dir=models_dir,
        results_dir=results_dir,
    )

    assert len(payload["models"]) == 5
    best_model_path = models_dir / "best_iris_model.joblib"
    metadata_path = models_dir / "model_metadata.json"
    eval_json_path = results_dir / "evaluation_results.json"
    comparison_csv_path = results_dir / "model_comparison.csv"
    report_csv_path = results_dir / "best_model_classification_report.csv"

    for artifact in [
        best_model_path,
        metadata_path,
        eval_json_path,
        comparison_csv_path,
        report_csv_path,
        results_dir / "model_comparison.png",
        results_dir / "confusion_matrix_best_model.png",
        results_dir / "confusion_matrices_all_models.png",
    ]:
        assert artifact.exists()
        assert artifact.stat().st_size > 0

    with eval_json_path.open("r", encoding="utf-8") as f:
        saved_eval = json.load(f)
    assert len(saved_eval["models"]) == 5

    comp_df = pd.read_csv(comparison_csv_path)
    assert len(comp_df) == 5

    predictor = IrisPredictor(model_path=best_model_path, metadata_path=metadata_path)

    setosa = predictor.predict(5.1, 3.5, 1.4, 0.2)
    versicolor = predictor.predict(6.0, 2.7, 4.2, 1.3)
    virginica = predictor.predict(6.9, 3.1, 5.4, 2.1)

    assert setosa["predicted_species"] == "Iris Setosa"
    assert versicolor["predicted_species"] == "Iris Versicolor"
    assert virginica["predicted_species"] == "Iris Virginica"
    assert setosa["warnings"] == []
    assert abs(sum(setosa["class_probabilities"].values()) - 1.0) < 1e-2


def test_prediction_input_validation() -> None:
    """Verify invalid measurements are rejected and extreme positive values warn."""
    with pytest.raises(ValueError, match="greater than 0"):
        validate_iris_measurements(0.0, 3.0, 1.4, 0.2)

    with pytest.raises(ValueError, match="greater than 0"):
        validate_iris_measurements(5.1, -1.0, 1.4, 0.2)

    with pytest.raises(ValueError, match="finite"):
        validate_iris_measurements(math.nan, 3.0, 1.4, 0.2)

    with pytest.raises(ValueError, match="finite"):
        validate_iris_measurements(math.inf, 3.0, 1.4, 0.2)

    with pytest.raises(ValueError, match="boolean"):
        validate_iris_measurements(True, 3.0, 1.4, 0.2)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="valid number"):
        validate_iris_measurements("abc", 3.0, 1.4, 0.2)  # type: ignore[arg-type]

    cleaned, warnings = validate_iris_measurements(20.0, 3.0, 1.4, 0.2)
    assert cleaned["SepalLengthCm"] == 20.0
    assert len(warnings) == 1


def test_predict_helper_raises_when_model_missing(tmp_path: Path) -> None:
    """Verify clear error when model artifact path does not exist."""
    with pytest.raises(FileNotFoundError, match="Trained model not found"):
        predict_iris_species(5.1, 3.5, 1.4, 0.2, model_path=tmp_path / "missing.joblib")
