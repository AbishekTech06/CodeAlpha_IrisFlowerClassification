"""Data loading, validation, splitting, and preprocessing pipeline utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "dataset" / "Iris.csv"

FEATURE_COLUMNS: list[str] = [
    "SepalLengthCm",
    "SepalWidthCm",
    "PetalLengthCm",
    "PetalWidthCm",
]

FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "SepalLengthCm": "Sepal Length (cm)",
    "SepalWidthCm": "Sepal Width (cm)",
    "PetalLengthCm": "Petal Length (cm)",
    "PetalWidthCm": "Petal Width (cm)",
}

TARGET_COLUMN = "Species"
ID_COLUMN = "Id"

EXPECTED_SPECIES: tuple[str, ...] = (
    "Iris Setosa",
    "Iris Versicolor",
    "Iris Virginica",
)

RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_iris_dataset(csv_path: Path | str = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """Load the Iris dataset from a local CSV file and verify required columns."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)
    required_columns = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing_columns = sorted(required_columns - set(df.columns))
    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {missing_columns}. "
            f"Found columns: {list(df.columns)}"
        )

    return df


def validate_dataset(df: pd.DataFrame, strict: bool = True) -> dict[str, Any]:
    """Validate dataset schema, missing values, duplicates, dtypes, and classes."""
    errors: list[str] = []

    if df.empty:
        errors.append("Dataset is empty.")

    missing_columns = [
        col for col in [*FEATURE_COLUMNS, TARGET_COLUMN] if col not in df.columns
    ]
    if missing_columns:
        errors.append(f"Missing required columns: {missing_columns}")

    missing_values = {col: int(df[col].isna().sum()) for col in df.columns}
    total_missing = int(sum(missing_values.values()))
    if total_missing > 0:
        errors.append(f"Dataset contains {total_missing} missing value(s): {missing_values}")

    non_numeric_features = [
        col
        for col in FEATURE_COLUMNS
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col])
    ]
    if non_numeric_features:
        errors.append(f"Feature columns must be numeric: {non_numeric_features}")

    feature_cols_present = [col for col in FEATURE_COLUMNS if col in df.columns]
    if feature_cols_present:
        non_positive_counts = {
            col: int((df[col] <= 0).sum())
            for col in feature_cols_present
            if pd.api.types.is_numeric_dtype(df[col]) and (df[col] <= 0).any()
        }
        if non_positive_counts:
            errors.append(
                f"Feature measurements must be strictly positive: {non_positive_counts}"
            )

    class_distribution: dict[str, int] = {}
    if TARGET_COLUMN in df.columns:
        counts = df[TARGET_COLUMN].value_counts()
        class_distribution = {str(k): int(v) for k, v in counts.items()}
        observed_species = set(class_distribution.keys())
        unexpected_species = sorted(observed_species - set(EXPECTED_SPECIES))
        missing_species = sorted(set(EXPECTED_SPECIES) - observed_species)
        if unexpected_species:
            errors.append(f"Unexpected species labels found: {unexpected_species}")
        if missing_species:
            errors.append(f"Expected species labels missing: {missing_species}")

    measurement_columns = [
        col for col in [*FEATURE_COLUMNS, TARGET_COLUMN] if col in df.columns
    ]
    duplicate_rows_all = int(df.duplicated().sum())
    duplicate_measurements = (
        int(df.duplicated(subset=measurement_columns).sum())
        if measurement_columns
        else 0
    )

    report: dict[str, Any] = {
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": missing_values,
        "total_missing_values": total_missing,
        "duplicate_rows_including_id": duplicate_rows_all,
        "duplicate_measurement_rows": duplicate_measurements,
        "class_distribution": class_distribution,
        "is_balanced": len(set(class_distribution.values())) == 1
        if class_distribution
        else False,
        "is_valid": len(errors) == 0,
        "errors": errors,
    }

    if strict and errors:
        raise ValueError("Dataset validation failed: " + "; ".join(errors))

    return report


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate input features (excluding Id) and target species."""
    validate_dataset(df, strict=True)
    X = df[FEATURE_COLUMNS].astype(float).copy()
    y = df[TARGET_COLUMN].astype(str).copy()
    return X, y


def create_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform a stratified train-test split to preserve species proportions."""
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


def build_model_pipeline(estimator: BaseEstimator) -> Pipeline:
    """Wrap an estimator with StandardScaler in a Pipeline to avoid data leakage."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", estimator),
        ]
    )


def main() -> None:
    """Run dataset validation and display preprocessing split summary."""
    df = load_iris_dataset()
    report = validate_dataset(df, strict=True)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = create_train_test_split(X, y)

    print("Dataset Validation Summary")
    print("=" * 40)
    print(f"Samples: {report['n_rows']}, Columns: {report['n_columns']}")
    print(f"Missing Values: {report['total_missing_values']}")
    print(f"Duplicate Measurement Rows: {report['duplicate_measurement_rows']}")
    print(f"Class Distribution: {report['class_distribution']}")
    print(f"Train Shape: {X_train.shape}, Test Shape: {X_test.shape}")
    print(f"Train Class Counts: {y_train.value_counts().to_dict()}")
    print(f"Test Class Counts: {y_test.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
