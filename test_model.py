from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.predict import load_bundle, predict_one
from ml.preprocess import prepare_features, resolve_target, sensor_limits
from ml.train import train_workspace


def make_dataset(rows: int = 72) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    failure = np.array([0] * (rows - 12) + [1] * 12)
    rng.shuffle(failure)
    air = rng.normal(300, 2, rows)
    torque = rng.normal(40, 8, rows) + failure * 12
    return pd.DataFrame({
        "UDI": np.arange(rows),
        "Type": rng.choice(["L", "M", "H"], rows),
        "Air temperature [K]": air,
        "Process temperature [K]": air + rng.normal(10, 1, rows),
        "Rotational speed [rpm]": rng.normal(1500, 100, rows),
        "Torque [Nm]": torque,
        "Tool wear [min]": rng.integers(0, 250, rows),
        "TWF": failure,
        "Machine failure": failure,
    })


def test_training_saves_six_workspace_variants_and_predicts(tmp_path):
    source = tmp_path / "factory.csv"
    make_dataset().to_csv(source, index=False)
    metrics = train_workspace(source, tmp_path / "workspace", "Machine failure")

    assert len(metrics["comparison"]) == 6
    assert {row["display_name"] for row in metrics["comparison"]} == {
        "LogReg_ClassWeight",
        "LogReg_SMOTE",
        "RandomForest_ClassWeight",
        "RandomForest_SMOTE",
        "XGBoost_ClassWeight",
        "XGBoost_SMOTE",
    }
    assert metrics["best_model"]["name"]
    assert len(metrics["available_models"]) == 6
    assert all(
        len(row["confusion_matrix"]) == 2
        and len(row["roc_curve"]["fpr"]) == len(row["roc_curve"]["tpr"])
        and len(row["pr_curve"]["recall"]) == len(row["pr_curve"]["precision"])
        and "cv_recall" in row
        for row in metrics["comparison"]
    )
    bundle = load_bundle(tmp_path / "workspace")
    assert set(bundle["models"]) == set(metrics["available_models"])
    assert "UDI" not in metrics["features"]
    assert "TWF" not in metrics["features"]
    values = {
        "Type": "L",
        "Air temperature [K]": 300.0,
        "Process temperature [K]": 310.0,
        "Rotational speed [rpm]": 1500.0,
        "Torque [Nm]": 40.0,
        "Tool wear [min]": 100.0,
    }
    result = predict_one(tmp_path / "workspace", values)
    assert 0 <= result["failure_probability"] <= 1
    assert result["risk_level"] in {"Low", "Medium", "High"}
    assert result["model_name"]
    assert result["top_factors"]
    switched = predict_one(
        tmp_path / "workspace", values, model_name="RandomForest_SMOTE"
    )
    assert switched["model_name"] == "RandomForest_SMOTE"
    assert 0 <= switched["failure_probability"] <= 1
    assert (tmp_path / "workspace" / "model.joblib").exists()


def test_target_lookup_and_sensor_aliases_are_normalized():
    rows = 16
    labels = [0] * 8 + [1] * 8
    frame = pd.DataFrame({
        " machine_type ": ["L", "M", "H", "L"] * 4,
        "air_temperature": np.linspace(295, 304, rows),
        "process_temperature": np.linspace(305, 314, rows),
        "rotational_speed": np.linspace(1200, 2500, rows),
        "torque": np.linspace(20, 70, rows),
        "tool_wear": np.linspace(0, 250, rows),
        "failure": labels,
    })
    target = resolve_target(frame, "  failure ")
    assert target == "failure"
    features, y = prepare_features(frame, target)
    assert len(y) == rows
    assert {
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Temperature difference [K]",
        "Power proxy",
        "Wear torque interaction",
    }.issubset(features.columns)
    limits = sensor_limits(frame, target)
    assert {item["name"] for item in limits} >= {
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    }

    with pytest.raises(ValueError, match="Available columns"):
        resolve_target(frame, "The target column is failure")
    imbalanced = frame.copy()
    imbalanced[target] = [0] * 13 + [1] * 3
    with pytest.raises(ValueError, match="at least 4 samples"):
        prepare_features(imbalanced, target)
    short = frame.iloc[:10].copy()
    short[target] = [0] * 5 + [1] * 5
    with pytest.raises(ValueError, match="at least 12 complete"):
        prepare_features(short, target)
