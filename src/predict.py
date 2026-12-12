"""Reusable inference and input validation module for Iris species prediction."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.data_preprocessing import FEATURE_COLUMNS, PROJECT_ROOT

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best_iris_model.joblib"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"

MIN_REASONABLE_CM = 0.1
MAX_REASONABLE_CM = 15.0


def validate_iris_measurements(
    sepal_length: float,
    sepal_width: float,
    petal_length: float,
    petal_width: float,
) -> tuple[dict[str, float], list[str]]:
    """Validate numerical Iris flower measurements and return cleaned dict + warnings."""
    raw_inputs = {
        "SepalLengthCm": sepal_length,
        "SepalWidthCm": sepal_width,
        "PetalLengthCm": petal_length,
        "PetalWidthCm": petal_width,
    }

    cleaned: dict[str, float] = {}
    warnings: list[str] = []

    for name, value in raw_inputs.items():
        if isinstance(value, bool):
            raise ValueError(f"{name} must be a positive number, not a boolean.")
        try:
            numeric_val = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a valid number, got {value!r}.") from exc

        if not math.isfinite(numeric_val):
            raise ValueError(f"{name} must be finite (not NaN or Inf), got {value!r}.")
        if numeric_val <= 0.0:
            raise ValueError(f"{name} must be strictly greater than 0 cm, got {numeric_val}.")

        if numeric_val < MIN_REASONABLE_CM or numeric_val > MAX_REASONABLE_CM:
            warnings.append(
                f"{name}={numeric_val} cm is outside the typical Iris biological range "
                f"[{MIN_REASONABLE_CM}, {MAX_REASONABLE_CM}] cm."
            )

        cleaned[name] = numeric_val

    return cleaned, warnings


class IrisPredictor:
    """Wrapper around the trained Scikit-learn Pipeline for single/batch inference."""

    def __init__(
        self,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        metadata_path: Path | str = DEFAULT_METADATA_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {self.model_path}. "
                "Run 'python -m src.train_model' first."
            )

        self.pipeline = joblib.load(self.model_path)
        self.metadata: dict[str, Any] = {}
        if self.metadata_path.exists():
            with self.metadata_path.open("r", encoding="utf-8") as f:
                self.metadata = json.load(f)

    def predict(
        self,
        sepal_length: float,
        sepal_width: float,
        petal_length: float,
        petal_width: float,
    ) -> dict[str, Any]:
        """Validate inputs and predict Iris species with class probabilities."""
        cleaned_features, warnings = validate_iris_measurements(
            sepal_length=sepal_length,
            sepal_width=sepal_width,
            petal_length=petal_length,
            petal_width=petal_width,
        )

        input_df = pd.DataFrame([cleaned_features], columns=FEATURE_COLUMNS)
        predicted_species = str(self.pipeline.predict(input_df)[0])

        class_probabilities: dict[str, float] = {}
        confidence: float | None = None
        if hasattr(self.pipeline, "predict_proba"):
            probs = self.pipeline.predict_proba(input_df)[0]
            classes = [str(c) for c in self.pipeline.classes_]
            class_probabilities = {
                cls: round(float(prob), 4) for cls, prob in zip(classes, probs)
            }
            confidence = class_probabilities.get(predicted_species)

        return {
            "predicted_species": predicted_species,
            "confidence": confidence,
            "class_probabilities": class_probabilities,
            "input_features": cleaned_features,
            "model_name": self.metadata.get("best_model_name", "Unknown"),
            "warnings": warnings,
        }


def predict_iris_species(
    sepal_length: float,
    sepal_width: float,
    petal_length: float,
    petal_width: float,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Convenience function to predict Iris species from four flower measurements."""
    predictor = IrisPredictor(model_path=model_path)
    return predictor.predict(
        sepal_length=sepal_length,
        sepal_width=sepal_width,
        petal_length=petal_length,
        petal_width=petal_width,
    )


def _prompt_float(label: str) -> float:
    """Prompt user interactively until a valid floating-point measurement is entered."""
    while True:
        raw = input(f"Enter {label} (cm): ").strip()
        try:
            value = float(raw)
            if not math.isfinite(value) or value <= 0:
                print("Value must be a finite positive number (> 0). Please try again.")
                continue
            return value
        except ValueError:
            print(f"Invalid number {raw!r}. Please enter a numeric value.")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict Iris flower species from sepal and petal measurements."
    )
    parser.add_argument("--sepal-length", type=float, help="Sepal length in cm")
    parser.add_argument("--sepal-width", type=float, help="Sepal width in cm")
    parser.add_argument("--petal-length", type=float, help="Petal length in cm")
    parser.add_argument("--petal-width", type=float, help="Petal width in cm")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Prompt interactively for flower measurements.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output prediction result as formatted JSON.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for Iris species prediction."""
    args = _parse_args()

    cli_values = [
        args.sepal_length,
        args.sepal_width,
        args.petal_length,
        args.petal_width,
    ]
    if args.interactive or any(val is None for val in cli_values):
        print("Iris Flower Species Predictor")
        print("=" * 35)
        sepal_length = (
            args.sepal_length
            if args.sepal_length is not None
            else _prompt_float("Sepal Length")
        )
        sepal_width = (
            args.sepal_width
            if args.sepal_width is not None
            else _prompt_float("Sepal Width")
        )
        petal_length = (
            args.petal_length
            if args.petal_length is not None
            else _prompt_float("Petal Length")
        )
        petal_width = (
            args.petal_width
            if args.petal_width is not None
            else _prompt_float("Petal Width")
        )
    else:
        sepal_length, sepal_width, petal_length, petal_width = cli_values  # type: ignore[misc]

    result = predict_iris_species(
        sepal_length=sepal_length,
        sepal_width=sepal_width,
        petal_length=petal_length,
        petal_width=petal_width,
    )

    if args.json:
        print(json.dumps(result, indent=2))
        return

    print("\nPrediction Result")
    print("-" * 35)
    print(f"Model Used:        {result['model_name']}")
    print(f"Predicted Species: {result['predicted_species']}")
    if result["confidence"] is not None:
        print(f"Confidence:        {result['confidence'] * 100:.2f}%")
    if result["class_probabilities"]:
        print("Class Probabilities:")
        for species, prob in result["class_probabilities"].items():
            print(f"  - {species:<16}: {prob * 100:6.2f}%")
    if result["warnings"]:
        print("Warnings:")
        for warning in result["warnings"]:
            print(f"  ! {warning}")


if __name__ == "__main__":
    main()
