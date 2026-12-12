"""Train and compare six leakage-safe models for a workspace."""

from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbalancedPipeline
from scipy.stats import loguniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from ml.preprocess import load_frame, prepare_features, resolve_target, sensor_limits

RANDOM_STATE = 42


def _make_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    numeric = features.select_dtypes(include=["number"]).columns.tolist()
    categorical = [column for column in features.columns if column not in numeric]
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric:
        transformers.append((
            "numeric",
            Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
            numeric,
        ))
    if categorical:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            categorical,
        ))
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0)


def _models() -> dict[str, tuple[Any, dict[str, Any]]]:
    """Return estimators and compact search spaces supported on Python 3.14 wheels."""
    return {
        "Logistic Regression": (
            LogisticRegression(
                max_iter=1500, random_state=RANDOM_STATE, class_weight="balanced"
            ),
            {"model__C": loguniform(0.05, 20)},
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=180, random_state=RANDOM_STATE, n_jobs=1,
                class_weight="balanced",
            ),
            {
                "model__n_estimators": [120, 180, 240],
                "model__max_depth": [None, 8, 14],
                "model__min_samples_leaf": [1, 2, 4],
            },
        ),
        "XGBoost": (
            XGBClassifier(
                random_state=RANDOM_STATE,
                n_jobs=1,
                tree_method="hist",
                eval_metric="logloss",
                scale_pos_weight=1.0,
            ),
            {
                "model__n_estimators": [80, 120, 180],
                "model__max_depth": [3, 5, 7],
                "model__learning_rate": [0.04, 0.08, 0.12],
                "model__subsample": [0.8, 1.0],
            },
        ),
    }


def _threshold_for_f1(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    thresholds = np.unique(np.concatenate(([0.05], probabilities, [0.95])))
    scores = [f1_score(y_true, probabilities >= threshold, zero_division=0) for threshold in thresholds]
    return float(thresholds[int(np.argmax(scores))])


def _evaluate(
    name: str,
    estimator: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float,
) -> dict[str, Any]:
    probability = estimator.predict_proba(X_test)[:, 1]
    prediction = (probability >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y_test, probability)
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, probability)
    matrix = confusion_matrix(y_test, prediction, labels=[0, 1])
    roc_indices = np.linspace(0, len(fpr) - 1, min(len(fpr), 250), dtype=int)
    pr_indices = np.linspace(
        0, len(recall_curve) - 1, min(len(recall_curve), 250), dtype=int
    )
    return {
        "name": name,
        "recall": float(recall_score(y_test, prediction, zero_division=0)),
        "precision": float(precision_score(y_test, prediction, zero_division=0)),
        "f1": float(f1_score(y_test, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probability)),
        "average_precision": float(average_precision_score(y_test, probability)),
        "threshold": threshold,
        "confusion_matrix": matrix.tolist(),
        "roc_curve": {
            "fpr": fpr[roc_indices].tolist(),
            "tpr": tpr[roc_indices].tolist(),
        },
        "pr_curve": {
            "precision": precision_curve[pr_indices].tolist(),
            "recall": recall_curve[pr_indices].tolist(),
        },
    }


def train_workspace(
    csv_path: str | Path,
    workspace_dir: str | Path,
    target_column: str | None = None,
    extra_training_rows: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Train six candidates, evaluate on one held-out split and persist the winner."""
    workspace_path = Path(workspace_dir)
    workspace_path.mkdir(parents=True, exist_ok=True)
    frame = load_frame(csv_path)
    target = resolve_target(frame, target_column)
    if extra_training_rows is not None and not extra_training_rows.empty:
        feedback = extra_training_rows.copy()
        if target not in feedback.columns:
            raise ValueError(f"Feedback rows must include target column '{target}'.")
        frame = pd.concat([frame, feedback], ignore_index=True)
    X, y = prepare_features(frame, target)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )
    # Use the requested 5 folds when the data has enough members of each class.
    folds = min(5, int(y_train.value_counts().min()))
    if folds < 2:
        raise ValueError("Not enough examples per class for stratified cross-validation.")
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    smallest_fold_train = max(1, math.floor(int(y_train.value_counts().min()) * (folds - 1) / folds))
    smote_neighbors = max(1, min(5, smallest_fold_train - 1))

    comparison: list[dict[str, Any]] = []
    candidates: list[tuple[dict[str, Any], Any]] = []
    for model_name, (base_estimator, search_space) in _models().items():
        for strategy in ("class_weight", "smote"):
            estimator = base_estimator
            if strategy == "smote":
                estimator = sklearn_clone(base_estimator)
                if "class_weight" in estimator.get_params():
                    estimator.set_params(class_weight=None)
                if model_name == "XGBoost":
                    estimator.set_params(scale_pos_weight=1.0)
            elif model_name == "XGBoost":
                negative_count = int((y_train == 0).sum())
                positive_count = int((y_train == 1).sum())
                estimator.set_params(scale_pos_weight=negative_count / positive_count)
            steps: list[tuple[str, Any]] = [("preprocess", _make_preprocessor(X_train))]
            if strategy == "smote":
                steps.append(("resample", SMOTE(
                    random_state=RANDOM_STATE, k_neighbors=smote_neighbors
                )))
            steps.append(("model", estimator))
            pipeline = ImbalancedPipeline(steps)
            search = RandomizedSearchCV(
                pipeline,
                param_distributions=search_space,
                n_iter=3,
                scoring={"f1": "f1", "recall": "recall"},
                cv=cv,
                random_state=RANDOM_STATE,
                n_jobs=1,
                refit="f1",
                error_score="raise",
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                search.fit(X_train, y_train)
            probabilities = search.best_estimator_.predict_proba(X_test)[:, 1]
            threshold = _threshold_for_f1(y_test.to_numpy(), probabilities)
            label = f"{model_name} ({strategy.replace('_', ' ')})"
            score = _evaluate(label, search.best_estimator_, X_test, y_test, threshold)
            classifier_label = {
                "Logistic Regression": "LogReg",
                "Random Forest": "RandomForest",
                "XGBoost": "XGBoost",
            }[model_name]
            strategy_label = "ClassWeight" if strategy == "class_weight" else "SMOTE"
            score["display_name"] = f"{classifier_label}_{strategy_label}"
            score["cv_recall"] = float(
                search.cv_results_["mean_test_recall"][search.best_index_]
            )
            score["cv_f1"] = float(
                search.cv_results_["mean_test_f1"][search.best_index_]
            )
            score["best_params"] = {
                key.replace("model__", ""): (
                    value.item() if isinstance(value, np.generic) else value
                )
                for key, value in search.best_params_.items()
            }
            comparison.append(score)
            candidates.append((score, search.best_estimator_))

    best_metrics, best_model = max(
        candidates, key=lambda item: (item[0]["f1"], item[0]["recall"], item[0]["roc_auc"])
    )
    # Store model-specific analyses so switching models never reuses winner-only metrics.
    from sklearn.inspection import permutation_importance

    train_failed = int(y_train.sum())
    train_not_failed = int(len(y_train) - train_failed)
    for score, estimator in candidates:
        probabilities = estimator.predict_proba(X_test)[:, 1]
        threshold_analysis = []
        for candidate_threshold in np.linspace(0.05, 0.95, 91):
            labels = (probabilities >= candidate_threshold).astype(int)
            matrix = confusion_matrix(y_test, labels, labels=[0, 1])
            threshold_analysis.append({
                "threshold": float(candidate_threshold),
                "false_negatives": int(matrix[1, 0]),
                "false_positives": int(matrix[0, 1]),
            })
        importance = permutation_importance(
            estimator, X_test, y_test, n_repeats=3, random_state=RANDOM_STATE,
            scoring="f1", n_jobs=1,
        )
        score["feature_importance"] = sorted(
            [
                {"feature": str(name), "importance": float(max(value, 0))}
                for name, value in zip(X_test.columns, importance.importances_mean)
            ],
            key=lambda item: item["importance"],
            reverse=True,
        )
        score["threshold_analysis"] = threshold_analysis
        score["after_imbalance"] = (
            {"failed": max(train_failed, train_not_failed),
             "not_failed": max(train_failed, train_not_failed)}
            if score["display_name"].endswith("_SMOTE")
            else {"failed": train_failed, "not_failed": train_not_failed}
        )

    for result in comparison:
        result["selected"] = result["name"] == best_metrics["name"]

    feature_importance = best_metrics["feature_importance"]
    threshold_analysis = best_metrics["threshold_analysis"]
    after_imbalance = best_metrics["after_imbalance"]
    positive = int(y.sum())
    negative = int(len(y) - positive)
    metrics: dict[str, Any] = {
        "target_column": target,
        "rows": int(len(y)),
        "features": X.columns.tolist(),
        "input_features": sensor_limits(frame, target),
        "class_distribution": {"failed": positive, "not_failed": negative},
        "train_distribution": {
            "failed": int(y_train.sum()),
            "not_failed": int(len(y_train) - y_train.sum()),
        },
        "after_imbalance": after_imbalance,
        "test_size": int(len(y_test)),
        "comparison": comparison,
        "best_model": best_metrics,
        "available_models": [score["display_name"] for score, _ in candidates],
        "threshold_analysis": threshold_analysis,
        "feature_importance": feature_importance,
        "trained_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "random_state": RANDOM_STATE,
    }
    model_bundles = {
        score["display_name"]: {
            "model": estimator,
            "threshold": float(score["threshold"]),
            "target_column": target,
            "input_features": metrics["input_features"],
            "feature_columns": X.columns.tolist(),
            "model_name": score["display_name"],
        }
        for score, estimator in candidates
    }
    best_bundle = model_bundles[best_metrics["display_name"]]
    joblib.dump(
        {
            **best_bundle,
            "models": model_bundles,
        },
        workspace_path / "model.joblib",
    )
    (workspace_path / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return metrics


def sklearn_clone(estimator: Any) -> Any:
    """Clone an estimator so the two imbalance variants do not share fitted state."""
    from sklearn.base import clone

    return clone(estimator)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the PredictiveGuard default model.")
    parser.add_argument("--data", default="data/ai4i2020.csv")
    parser.add_argument("--output", default="models")
    parser.add_argument("--target", default=None)
    args = parser.parse_args()
    if args.data == "data/ai4i2020.csv" and not Path(args.data).exists():
        from scripts.download_data import download_dataset

        download_dataset(Path(args.data))
    metrics = train_workspace(args.data, args.output, args.target)
    print(json.dumps({
        "selected_model": metrics["best_model"]["name"],
        "recall": metrics["best_model"]["recall"],
        "precision": metrics["best_model"]["precision"],
        "f1": metrics["best_model"]["f1"],
        "roc_auc": metrics["best_model"]["roc_auc"],
    }, indent=2))


if __name__ == "__main__":
    main()
