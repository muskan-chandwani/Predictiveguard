"""Workspace model loading and human-readable per-prediction explanations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from ml.preprocess import canonicalize_sensor_values, engineer_features


def load_bundle(workspace_dir: str | Path) -> dict[str, Any]:
    path = Path(workspace_dir) / "model.joblib"
    if not path.exists():
        raise FileNotFoundError("Train a model in this workspace before predicting.")
    return joblib.load(path)


def _select_bundle(bundle: dict[str, Any], model_name: str | None) -> dict[str, Any]:
    if model_name is None:
        return bundle
    candidates = bundle.get("models", {})
    selected = next(
        (
            candidate
            for name, candidate in candidates.items()
            if model_name in {name, candidate.get("model_name")}
        ),
        None,
    )
    if selected is None:
        if model_name == bundle.get("model_name"):
            return bundle
        raise ValueError(f"Model '{model_name}' is not available in this workspace.")
    return selected


def _prepare_features(rows: pd.DataFrame, bundle: dict[str, Any]) -> pd.DataFrame:
    features = engineer_features(rows)
    for column in bundle["feature_columns"]:
        if column not in features:
            features[column] = 0
    return features[bundle["feature_columns"]]


def _prediction_fields(probability: float, threshold: float, model_name: str | None) -> dict[str, Any]:
    return {
        "failure_probability": probability,
        "threshold": threshold,
        "predicted_failure": probability >= threshold,
        "risk_level": (
            "High" if probability >= max(threshold, 0.65)
            else "Medium" if probability >= min(threshold, 0.35)
            else "Low"
        ),
        "model_name": model_name,
    }


def predict_many(
    bundle: dict[str, Any],
    rows: pd.DataFrame,
    model_name: str | None = None,
) -> list[dict[str, Any]]:
    """Predict an uploaded batch with one model load and one vectorized inference."""
    selected = _select_bundle(bundle, model_name)
    features = _prepare_features(rows, selected)
    probabilities = selected["model"].predict_proba(features)[:, 1]
    threshold = float(selected["threshold"])
    selected_name = selected.get("model_name")
    return [
        _prediction_fields(float(probability), threshold, selected_name)
        for probability in probabilities
    ]


def predict_one(
    workspace_dir: str | Path,
    values: dict[str, Any],
    model_name: str | None = None,
) -> dict[str, Any]:
    bundle = _select_bundle(load_bundle(workspace_dir), model_name)
    values = canonicalize_sensor_values(values)
    row = pd.DataFrame([values])
    features = _prepare_features(row, bundle)
    model = bundle["model"]
    probability = float(model.predict_proba(features)[0, 1])
    threshold = float(bundle["threshold"])
    result = _prediction_fields(probability, threshold, bundle.get("model_name"))
    # Local perturbation attributes a probability change to each submitted feature.
    baseline_values = {}
    training_defaults = {
        item["name"]: item.get("default")
        for item in bundle["input_features"]
    }
    impacts: list[dict[str, Any]] = []
    for name in values:
        baseline_values[name] = training_defaults.get(name, values[name])
        perturbed = dict(values)
        perturbed[name] = baseline_values[name]
        perturbed_row = pd.DataFrame([perturbed])
        perturbed_features = engineer_features(perturbed_row)
        for column in bundle["feature_columns"]:
            if column not in perturbed_features:
                perturbed_features[column] = 0
        perturbed_features = perturbed_features[bundle["feature_columns"]]
        changed_probability = float(model.predict_proba(perturbed_features)[0, 1])
        impacts.append({
            "factor": name,
            "impact": probability - changed_probability,
            "direction": "increases risk" if probability > changed_probability else "reduces risk",
        })
    impacts.sort(key=lambda item: abs(item["impact"]), reverse=True)
    ordered_specs = bundle["input_features"]
    failure_type = "General equipment failure"
    if probability >= threshold:
        semantic = {str(spec["name"]).lower(): spec for spec in ordered_specs}
        wear_spec = semantic.get("tool wear [min]")
        temp_spec = semantic.get("process temperature [k]")
        air_spec = semantic.get("air temperature [k]")
        torque_spec = semantic.get("torque [nm]")
        speed_spec = semantic.get("rotational speed [rpm]")
        relative = []
        if wear_spec:
            relative.append((
                float(values[wear_spec["name"]]) / max(float(wear_spec["max"]), 1),
                "Tool wear",
            ))
        if temp_spec and air_spec:
            difference = float(values[temp_spec["name"]]) - float(values[air_spec["name"]])
            temp_range = max(float(temp_spec["max"]) - float(temp_spec["min"]), 1)
            relative.append((max(0.0, (10.0 - difference) / temp_range), "Heat dissipation"))
        if torque_spec and speed_spec:
            relative.append((
                float(values[torque_spec["name"]]) * float(values[speed_spec["name"]]),
                "Power",
            ))
        if wear_spec and torque_spec:
            relative.append((
                float(values[wear_spec["name"]]) * float(values[torque_spec["name"]]),
                "Overstrain",
            ))
        if relative:
            failure_type = max(relative, key=lambda item: item[0])[1]
    return {
        **result,
        "top_factors": impacts[:5],
        "predicted_failure_type": failure_type,
    }
