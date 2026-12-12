"""Authenticated workspace lifecycle, training, prediction and feedback APIs."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import secrets
import zipfile
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from pathlib import PurePosixPath
from typing import Any
from uuid import uuid4

import pandas as pd
from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import delete, desc, select
from sqlalchemy.orm import Session

from backend.database import AccessToken, Prediction, Workspace, get_db
from backend.schemas import (
    AssistantRequest,
    AuthResponse,
    DatasetUploadMetadata,
    FeedbackRequest,
    PredictionRequest,
    TrainResponse,
    WorkspaceCredentials,
)
from ml.predict import load_bundle, predict_many, predict_one
from ml.preprocess import (
    canonicalize_sensor_columns,
    canonicalize_sensor_values,
    load_frame,
    resolve_target,
)
from ml.train import train_workspace

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")
bearer = HTTPBearer(auto_error=False)
DATA_ROOT = Path("data") / "workspaces"
MODEL_ROOT = Path("models") / "workspaces"
TOKEN_LIFETIME = timedelta(days=14)
AUTHOR = "Muskan Girish Chandwani"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_UPLOAD_ROWS = 200_000
MAX_UPLOAD_COLUMNS = 100
PREVIEW_ROWS = 5


async def _load_dataset_upload(file: UploadFile) -> tuple[str, bytes, pd.DataFrame]:
    raw_name = (file.filename or "").replace("\\", "/")
    filename = "".join(
        character for character in PurePosixPath(raw_name).name
        if character.isprintable()
    ).strip()[:255]
    if not filename:
        raise HTTPException(status_code=400, detail="The uploaded file needs a valid filename.")
    suffix = Path(filename).suffix.lower()
    if suffix not in {".csv", ".xlsx"}:
        raise HTTPException(
            status_code=415,
            detail=(
                "Upload a CSV (.csv) or Excel workbook (.xlsx). "
                "Pickle/joblib models and software files are not accepted because "
                "loading untrusted model files can execute code."
            ),
        )
    if file.size is not None and file.size > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploads are limited to 25 MB.")
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploads are limited to 25 MB.")
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if suffix == ".xlsx":
        try:
            with zipfile.ZipFile(BytesIO(content)) as archive:
                files = archive.infolist()
                expanded_size = sum(item.file_size for item in files)
                if (
                    len(files) > 1_000
                    or expanded_size > 100 * 1024 * 1024
                    or "[Content_Types].xml" not in archive.namelist()
                    or "xl/workbook.xml" not in archive.namelist()
                ):
                    raise HTTPException(
                        status_code=422,
                        detail="The Excel file is invalid or exceeds safe workbook limits.",
                    )
        except zipfile.BadZipFile as exc:
            raise HTTPException(status_code=422, detail="The .xlsx file is not a valid Excel workbook.") from exc
    try:
        frame = load_frame(BytesIO(content), file_name=filename)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if len(frame) > MAX_UPLOAD_ROWS:
        raise HTTPException(status_code=413, detail="Datasets are limited to 200,000 rows.")
    if len(frame.columns) > MAX_UPLOAD_COLUMNS:
        raise HTTPException(status_code=413, detail="Datasets are limited to 100 columns.")
    return filename, content, frame


def _upload_metadata(
    filename: str,
    content: bytes,
    frame: pd.DataFrame,
    target_column: str,
) -> dict[str, Any]:
    return {
        "filename": filename,
        "format": Path(filename).suffix.removeprefix(".").upper(),
        "size_bytes": len(content),
        "rows": len(frame),
        "columns": frame.columns.tolist(),
        "target_column": target_column,
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
        "preview": json.loads(frame.head(PREVIEW_ROWS).to_json(orient="records")),
    }


def _password_hash(password: str, salt_hex: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), 310_000
    ).hex()


def _token_digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _new_token(db: Session, workspace: Workspace) -> str:
    token = secrets.token_urlsafe(36)
    db.add(AccessToken(
        token_hash=_token_digest(token),
        workspace_id=workspace.id,
        expires_at=datetime.now(timezone.utc) + TOKEN_LIFETIME,
    ))
    db.commit()
    return token


def require_workspace(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
    db: Session = Depends(get_db),
) -> Workspace:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="Sign in to a workspace to continue.")
    token = db.get(AccessToken, _token_digest(credentials.credentials))
    if token is None:
        raise HTTPException(status_code=401, detail="Workspace session is invalid or expired.")
    expires_at = token.expires_at
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    if expires_at <= datetime.now(timezone.utc):
        db.delete(token)
        db.commit()
        raise HTTPException(status_code=401, detail="Workspace session has expired. Sign in again.")
    workspace = db.get(Workspace, token.workspace_id)
    if workspace is None:
        raise HTTPException(status_code=401, detail="Workspace no longer exists.")
    return workspace


def _paths(workspace: Workspace) -> tuple[Path, Path]:
    data_dir = DATA_ROOT / workspace.id
    model_dir = MODEL_ROOT / workspace.id
    data_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, model_dir


def _read_metrics(model_dir: Path) -> dict[str, Any]:
    metrics_path = model_dir / "metrics.json"
    if not metrics_path.exists():
        raise HTTPException(status_code=409, detail="Train your model first.")
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def _model_metrics(
    metrics: dict[str, Any], model_name: str | None = None
) -> dict[str, Any]:
    best = metrics["best_model"]
    requested = model_name or best.get("display_name") or best["name"]
    for candidate in metrics["comparison"]:
        if requested in {candidate.get("display_name"), candidate.get("name")}:
            return candidate
    raise HTTPException(
        status_code=422,
        detail=f"Model '{requested}' is not part of this workspace's trained comparison.",
    )


def _available_model_names(model_dir: Path, metrics: dict[str, Any]) -> list[str]:
    try:
        bundle = load_bundle(model_dir)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail="Train your model first.") from exc
    saved_models = bundle.get("models")
    if isinstance(saved_models, dict) and saved_models:
        available = set(saved_models)
    else:
        available = {bundle.get("model_name") or metrics["best_model"].get("display_name")}
    return [
        candidate.get("display_name") or candidate["name"]
        for candidate in metrics["comparison"]
        if (candidate.get("display_name") or candidate["name"]) in available
    ]


def _require_available_model(
    model_dir: Path, metrics: dict[str, Any], model_name: str | None
) -> dict[str, Any]:
    selected = _model_metrics(metrics, model_name)
    name = selected.get("display_name") or selected["name"]
    if name not in _available_model_names(model_dir, metrics):
        raise HTTPException(
            status_code=409,
            detail=f"'{name}' has no saved estimator in this workspace. Retrain the workspace model.",
        )
    return selected


def _validate_values(values: dict[str, Any], bundle: dict[str, Any]) -> None:
    expected = {item["name"]: item for item in bundle["input_features"]}
    missing = []
    for name in expected:
        if name not in values:
            missing.append(name)
            continue
        value = values[name]
        if value is None or isinstance(value, str) and not value.strip():
            missing.append(name)
        elif isinstance(value, float) and math.isnan(value):
            missing.append(name)
    missing = sorted(missing)
    extra = sorted(set(values) - set(expected))
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"Missing sensor values: {', '.join(missing)}.",
        )
    if extra:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown sensor columns: {', '.join(extra)}.",
        )
    for name, spec in expected.items():
        value = values[name]
        if spec["type"] == "number":
            if isinstance(value, bool):
                raise HTTPException(status_code=422, detail=f"'{name}' must be a finite number.")
            try:
                number = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise HTTPException(
                    status_code=422, detail=f"'{name}' must be a finite number."
                ) from exc
            if not math.isfinite(number):
                detail = f"Missing sensor value: {name}." if math.isnan(number) else f"'{name}' must be a finite number."
                raise HTTPException(status_code=422, detail=detail)
            if not float(spec["min"]) <= number <= float(spec["max"]):
                raise HTTPException(
                    status_code=422,
                    detail=f"'{name}' must be between {spec['min']:.4g} and {spec['max']:.4g}.",
                )
            values[name] = number
        elif str(value) not in spec["choices"]:
            choices = ", ".join(spec["choices"])
            raise HTTPException(
                status_code=422,
                detail=f"'{name}' must be one of: {choices}.",
            )


def _attach_model_assessment(result: dict[str, Any], metrics: dict[str, Any]) -> None:
    """Combine the current probability margin with measured workspace model quality."""
    selected = _model_metrics(metrics, result.get("model_name"))
    probability = float(result["failure_probability"])
    threshold = float(result["threshold"])
    margin = abs(probability - threshold)
    confidence = max(probability, 1.0 - probability)
    roc_auc = float(selected["roc_auc"])
    cv_recall = float(selected.get("cv_recall", 0.0))

    if margin >= 0.2:
        signal_strength = "Strong"
    elif margin >= 0.08:
        signal_strength = "Moderate"
    else:
        signal_strength = "Weak · near threshold"

    if roc_auc >= 0.8 and cv_recall >= 0.7:
        reliability = "Good"
        reliability_note = "Held-out ROC-AUC and cross-validation recall are both strong."
    elif roc_auc >= 0.65 and cv_recall >= 0.55:
        reliability = "Review"
        reliability_note = "Model validation is moderate; review more outcomes before relying on alerts."
    else:
        reliability = "Warning"
        reliability_note = "Validation is weak; treat this output as an initial signal and review manually."

    status = "above" if probability >= threshold else "below"
    result["model_assessment"] = {
        "class_confidence": confidence,
        "confidence_is_calibrated": False,
        "decision_margin": margin,
        "threshold_status": f"{probability:.1%} is {status} the {threshold:.1%} decision threshold.",
        "signal_strength": signal_strength,
        "reliability": reliability,
        "reliability_note": reliability_note,
        "validation": {
            "roc_auc": roc_auc,
            "cv_recall": cv_recall,
            "f1": float(selected["f1"]),
        },
    }


def _prediction_payload(prediction: Prediction) -> dict[str, Any]:
    return {
        "id": prediction.id,
        "values": json.loads(prediction.input_json),
        "failure_probability": prediction.probability,
        "predicted_failure": prediction.predicted_failure,
        "actual_failure": prediction.actual_failure,
        "threshold": prediction.threshold,
        "model_name": prediction.model_name,
        "created_at": prediction.created_at.isoformat(),
    }


@router.get("/cost-threshold")
def recommend_cost_threshold(
    missed_failure_cost: float,
    false_alarm_cost: float,
    model_name: str | None = None,
    workspace: Workspace = Depends(require_workspace),
) -> dict[str, Any]:
    if missed_failure_cost <= 0 or false_alarm_cost <= 0:
        raise HTTPException(status_code=422, detail="Both cost values must be greater than zero.")
    _, model_dir = _paths(workspace)
    metrics = _read_metrics(model_dir)
    selected = _require_available_model(model_dir, metrics, model_name)
    candidates = selected.get("threshold_analysis", [])
    best_name = metrics["best_model"].get("display_name") or metrics["best_model"]["name"]
    selected_name = selected.get("display_name") or selected["name"]
    if not candidates and selected_name == best_name:
        candidates = metrics.get("threshold_analysis", [])
    if not candidates:
        raise HTTPException(
            status_code=409,
            detail=f"Threshold analysis is unavailable for '{selected.get('display_name', selected['name'])}'. Retrain this workspace.",
        )
    best = min(
        candidates,
        key=lambda item: (
            item["false_negatives"] * missed_failure_cost
            + item["false_positives"] * false_alarm_cost
        ),
    )
    return {
        "threshold": best["threshold"],
        "estimated_cost": (
            best["false_negatives"] * missed_failure_cost
            + best["false_positives"] * false_alarm_cost
        ),
        "false_negatives": best["false_negatives"],
        "false_positives": best["false_positives"],
        "model_name": selected.get("display_name") or selected["name"],
        "note": "Estimate is calculated on this workspace's held-out test set.",
    }


@router.post("/workspaces/register", response_model=AuthResponse, status_code=201)
def register_workspace(
    credentials: WorkspaceCredentials, db: Session = Depends(get_db)
) -> AuthResponse:
    name = credentials.name.strip()
    existing = db.scalar(select(Workspace).where(Workspace.name.ilike(name)))
    if existing is not None:
        raise HTTPException(status_code=409, detail="A workspace with this name already exists.")
    salt = secrets.token_hex(16)
    workspace = Workspace(
        id=str(uuid4()),
        name=name,
        password_salt=salt,
        password_hash=_password_hash(credentials.password, salt),
    )
    db.add(workspace)
    db.commit()
    db.refresh(workspace)
    _paths(workspace)
    return AuthResponse(
        access_token=_new_token(db, workspace),
        workspace_id=workspace.id,
        workspace_name=workspace.name,
    )


@router.post("/login", response_model=AuthResponse)
def login(credentials: WorkspaceCredentials, db: Session = Depends(get_db)) -> AuthResponse:
    workspace = db.scalar(select(Workspace).where(Workspace.name.ilike(credentials.name.strip())))
    if workspace is None or not secrets.compare_digest(
        workspace.password_hash, _password_hash(credentials.password, workspace.password_salt)
    ):
        raise HTTPException(status_code=401, detail="Workspace name or password is incorrect.")
    return AuthResponse(
        access_token=_new_token(db, workspace),
        workspace_id=workspace.id,
        workspace_name=workspace.name,
    )


@router.get("/me")
def workspace_info(workspace: Workspace = Depends(require_workspace)) -> dict[str, str]:
    return {"id": workspace.id, "name": workspace.name, "author": AUTHOR}


@router.post("/train", response_model=TrainResponse)
async def upload_and_train(
    file: UploadFile = File(...),
    target_column: str | None = Form(default=None, max_length=120),
    workspace: Workspace = Depends(require_workspace),
) -> TrainResponse:
    filename, content, frame = await _load_dataset_upload(file)
    data_dir, model_dir = _paths(workspace)
    data_path = data_dir / "training.csv"
    metadata_path = data_dir / "training-metadata.json"
    temporary_path = data_dir / f"training-{uuid4().hex}.csv"
    metadata_temporary_path = data_dir / f"metadata-{uuid4().hex}.tmp"
    try:
        target = resolve_target(frame, target_column)
        metadata = _upload_metadata(filename, content, frame, target)
        frame.to_csv(temporary_path, index=False)
        metrics = train_workspace(temporary_path, model_dir, target)
        metadata_temporary_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        temporary_path.replace(data_path)
        metadata_temporary_path.replace(metadata_path)
        logger.info("Trained workspace=%s rows=%s", workspace.id, metrics["rows"])
        return TrainResponse(
            message="Workspace model trained successfully.",
            metrics=metrics,
            upload=metadata,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        temporary_path.unlink(missing_ok=True)
        metadata_temporary_path.unlink(missing_ok=True)


@router.get("/dataset")
def workspace_dataset(workspace: Workspace = Depends(require_workspace)) -> dict[str, Any]:
    """Return metadata and preview rows for the workspace's active training upload."""
    data_dir, _ = _paths(workspace)
    metadata_path = data_dir / "training-metadata.json"
    if not metadata_path.exists():
        return {"uploaded": False}
    return json.loads(metadata_path.read_text(encoding="utf-8"))


@router.get("/metrics")
def workspace_metrics(workspace: Workspace = Depends(require_workspace)) -> dict[str, Any]:
    _, model_dir = _paths(workspace)
    metrics = _read_metrics(model_dir)
    available = _available_model_names(model_dir, metrics)
    response = dict(metrics)
    response["available_models"] = available
    requested_default = metrics["best_model"].get("display_name") or metrics["best_model"]["name"]
    response["active_model"] = (
        requested_default if requested_default in available else (available[0] if available else None)
    )
    return response


@router.post("/assistant")
def workspace_assistant(
    request: AssistantRequest,
    workspace: Workspace = Depends(require_workspace),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Answer common maintenance and chart questions using only this workspace's data."""
    _, model_dir = _paths(workspace)
    try:
        metrics = _read_metrics(model_dir)
    except HTTPException as exc:
        if exc.status_code == 409:
            return {
                "answer": "Train your workspace model first. After training, I can explain its metrics, charts, threshold and predictions.",
                "source": "workspace status",
                "suggestions": ["How do I train a model?"],
            }
        raise

    question = request.message.casefold()
    selected = _model_metrics(metrics, request.model_name)
    matrix = selected["confusion_matrix"]
    positives = matrix[1][0] + matrix[1][1]
    latest = None
    if request.prediction_id is not None:
        latest = db.scalar(
            select(Prediction).where(
                Prediction.id == request.prediction_id,
                Prediction.workspace_id == workspace.id,
            )
        )
    elif any(word in question for word in ("latest", "last", "prediction", "risk")):
        latest = db.scalar(
            select(Prediction)
            .where(Prediction.workspace_id == workspace.id)
            .order_by(desc(Prediction.created_at))
        )

    if any(word in question for word in ("roc", "auc", "curve", "graph", "chart")):
        answer = (
            f"Your selected model is {selected['name']} with ROC-AUC {selected['roc_auc']:.1%}. "
            "The ROC curve plots true-positive rate against false-positive rate; curves closer "
            "to the top-left are better. The dashed diagonal is random ranking. The precision-recall "
            "curve is especially useful when failures are rare. On your held-out test set, "
            f"recall is {selected['recall']:.1%} and precision is {selected['precision']:.1%}. "
            f"The confusion matrix shows {matrix[1][1]} detected failures and {matrix[1][0]} missed "
            f"failures out of {positives} actual failures."
        )
        source = "this workspace's held-out test set"
    elif any(word in question for word in ("recall", "miss", "false negative", "missed")):
        answer = (
            f"Selected-model recall is {selected['recall']:.1%}: it detected {matrix[1][1]} "
            f"of {positives} failures in the held-out test set and missed {matrix[1][0]}. "
            f"The current probability threshold is {selected['threshold']:.3f}. Lowering it can "
            "catch more failures but may increase false alarms; use the cost-aware threshold control "
            "to compare that trade-off on this workspace's test data."
        )
        source = "this workspace's held-out test set"
    elif any(word in question for word in ("precision", "false alarm", "false positive")):
        answer = (
            f"Selected-model precision is {selected['precision']:.1%}. Of {matrix[0][1] + matrix[1][1]} "
            f"machines flagged as failures in the held-out test set, {matrix[1][1]} were actual failures "
            f"and {matrix[0][1]} were false alarms. Its F1-score is {selected['f1']:.1%}."
        )
        source = "this workspace's held-out test set"
    elif any(word in question for word in ("model", "best", "compare", "algorithm")):
        answer = (
            f"The selected candidate is {selected['name']}: Recall {selected['recall']:.1%}, "
            f"Precision {selected['precision']:.1%}, F1 {selected['f1']:.1%}, and "
            f"ROC-AUC {selected['roc_auc']:.1%}, at threshold {selected['threshold']:.3f}. "
            f"It was selected from {len(metrics['comparison'])} model/imbalance combinations."
        )
        source = "this workspace's model comparison"
    elif any(word in question for word in ("data", "failure type", "feature", "sensor", "why")):
        factors = ", ".join(
            item["feature"] for item in metrics["feature_importance"][:3]
        ) or "not available"
        answer = (
            f"Your training data contains {metrics['rows']:,} labeled rows and "
            f"{metrics['class_distribution']['failed']:,} failures. The most influential "
            f"features by permutation importance are {factors}. Importance describes how much "
            "test-set F1 changes when a feature is shuffled; it is not proof of cause."
        )
        source = "this workspace's training and test data"
    elif latest is not None:
        answer = (
            f"The latest workspace prediction has a {latest.probability:.1%} failure probability "
            f"with decision threshold {latest.threshold:.1%}; the model "
            f"{'flagged it as a failure risk' if latest.predicted_failure else 'did not flag it'}. "
            "Record the actual outcome when known so live performance can be measured."
        )
        source = "this workspace's prediction history"
    else:
        answer = (
            f"This workspace's selected model is {selected['name']} (F1 {selected['f1']:.1%}, "
            f"ROC-AUC {selected['roc_auc']:.1%}). Ask me about charts, recall, precision, "
            "the model comparison, sensor importance, or a recent prediction."
        )
        source = "this workspace's model"
    return {
        "answer": answer,
        "source": source,
        "suggestions": [
            "How do I read the ROC graph?",
            "How many failures did the model miss?",
            "Which sensors matter most?",
        ],
    }


@router.post("/predict")
def predict(
    request: PredictionRequest,
    workspace: Workspace = Depends(require_workspace),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    _, model_dir = _paths(workspace)
    try:
        metrics = _read_metrics(model_dir)
        selected = _require_available_model(model_dir, metrics, request.model_name)
        bundle = load_bundle(model_dir)
        values = canonicalize_sensor_values(request.values)
        _validate_values(values, bundle)
        model_name = selected.get("display_name") or selected["name"]
        result = predict_one(model_dir, values, model_name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _attach_model_assessment(result, metrics)
    if request.record_history:
        prediction = Prediction(
            workspace_id=workspace.id,
            input_json=json.dumps(values),
            probability=result["failure_probability"],
            predicted_failure=result["predicted_failure"],
            actual_failure=None,
            threshold=result["threshold"],
            model_name=result["model_name"],
        )
        db.add(prediction)
        db.commit()
        db.refresh(prediction)
        result["id"] = prediction.id
    result["maintenance_recommendation"] = (
        "Schedule an inspection before the next production run and verify the highest-risk sensors."
        if result["predicted_failure"]
        else "Continue normal monitoring; review sensor trends at the next planned maintenance window."
    )
    return result


@router.post("/predict/preview")
def preview_prediction(
    request: PredictionRequest,
    workspace: Workspace = Depends(require_workspace),
) -> dict[str, Any]:
    """Assess a what-if scenario without adding it to the prediction history."""
    _, model_dir = _paths(workspace)
    try:
        metrics = _read_metrics(model_dir)
        selected = _require_available_model(model_dir, metrics, request.model_name)
        bundle = load_bundle(model_dir)
        values = canonicalize_sensor_values(request.values)
        _validate_values(values, bundle)
        model_name = selected.get("display_name") or selected["name"]
        result = predict_one(model_dir, values, model_name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _attach_model_assessment(result, metrics)
    result["maintenance_recommendation"] = (
        "Schedule an inspection before the next production run."
        if result["predicted_failure"]
        else "Continue normal monitoring."
    )
    return result


@router.post("/predict/batch")
async def predict_batch(
    file: UploadFile = File(...),
    model_name: str | None = Form(default=None),
    workspace: Workspace = Depends(require_workspace),
    db: Session = Depends(get_db),
) -> StreamingResponse:
    filename, _, frame = await _load_dataset_upload(file)
    _, model_dir = _paths(workspace)
    try:
        metrics = _read_metrics(model_dir)
        selected = _require_available_model(model_dir, metrics, model_name)
        bundle = load_bundle(model_dir)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    expected_columns = [item["name"] for item in bundle["input_features"]]
    allowed_extra_columns = {
        metrics["target_column"].strip().lower(),
        "udi", "product id", "twf", "hdf", "pwf", "osf", "rnf",
    }
    try:
        frame = canonicalize_sensor_columns(
            frame, excluded_columns={metrics["target_column"]}
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    missing_columns = [name for name in expected_columns if name not in frame.columns]
    extra_columns = [
        name for name in frame.columns
        if name not in expected_columns and name.strip().lower() not in allowed_extra_columns
    ]
    if missing_columns:
        raise HTTPException(
            status_code=422,
            detail=f"Missing required sensor columns: {', '.join(missing_columns)}.",
        )
    if extra_columns:
        raise HTTPException(
            status_code=422,
            detail=f"Unexpected columns: {', '.join(extra_columns)}.",
        )
    frame = frame.loc[:, expected_columns]
    selected_model_name = selected.get("display_name") or selected["name"]
    results = []
    records = []
    input_rows = []
    for index, row in frame.iterrows():
        values = {}
        for column in expected_columns:
            value = row[column]
            if pd.isna(value):
                raise HTTPException(
                    status_code=422,
                    detail=f"Row {index + 2} is missing a value for '{column}'.",
                )
            values[column] = value.item() if hasattr(value, "item") else value
        _validate_values(values, bundle)
        input_rows.append(values)
    batch_predictions = predict_many(
        bundle, pd.DataFrame(input_rows, columns=expected_columns), selected_model_name
    )
    for index, (values, prediction) in enumerate(zip(input_rows, batch_predictions), start=1):
        records.append(Prediction(
            workspace_id=workspace.id,
            input_json=json.dumps(values),
            probability=prediction["failure_probability"],
            predicted_failure=prediction["predicted_failure"],
            threshold=prediction["threshold"],
            model_name=prediction["model_name"],
        ))
        results.append({
            "row": index,
            **values,
            **{key: prediction[key] for key in ("failure_probability", "predicted_failure", "risk_level")},
            "model_name": prediction["model_name"],
        })
    db.add_all(records)
    db.commit()
    output = pd.DataFrame(results).to_csv(index=False).encode("utf-8")
    from io import BytesIO

    return StreamingResponse(
        BytesIO(output),
        media_type="text/csv",
        headers={
            "Content-Disposition": 'attachment; filename="predictiveguard-results.csv"',
            "X-PredictiveGuard-Upload-Filename": filename,
            "X-PredictiveGuard-Row-Count": str(len(frame)),
        },
    )


@router.get("/history")
def prediction_history(
    response: Response,
    limit: int = 100,
    workspace: Workspace = Depends(require_workspace),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    if not 1 <= limit <= 500:
        raise HTTPException(status_code=422, detail="Limit must be between 1 and 500.")
    records = db.scalars(
        select(Prediction)
        .where(Prediction.workspace_id == workspace.id)
        .order_by(desc(Prediction.created_at))
        .limit(limit)
    ).all()
    return {"items": [_prediction_payload(item) for item in records]}


@router.delete("/history")
def clear_prediction_history(
    workspace: Workspace = Depends(require_workspace),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    result = db.execute(
        delete(Prediction).where(Prediction.workspace_id == workspace.id)
    )
    deleted_count = int(result.rowcount or 0)
    db.commit()
    logger.info(
        "Cleared prediction history workspace=%s deleted=%s",
        workspace.id,
        deleted_count,
    )
    return {
        "message": f"Deleted {deleted_count} prediction record(s).",
        "deleted_count": deleted_count,
    }


@router.delete("/history/{prediction_id}")
def delete_prediction_history_item(
    prediction_id: int,
    workspace: Workspace = Depends(require_workspace),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    result = db.execute(
        delete(Prediction).where(
            Prediction.id == prediction_id,
            Prediction.workspace_id == workspace.id,
        )
    )
    if not result.rowcount:
        db.rollback()
        raise HTTPException(
            status_code=404,
            detail="Prediction not found in this workspace.",
        )
    db.commit()
    logger.info(
        "Deleted prediction workspace=%s prediction=%s",
        workspace.id,
        prediction_id,
    )
    return {
        "message": "Prediction deleted.",
        "prediction_id": prediction_id,
    }


@router.post("/history/{prediction_id}/feedback")
def add_actual_outcome(
    prediction_id: int,
    request: FeedbackRequest,
    workspace: Workspace = Depends(require_workspace),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    prediction = db.scalar(
        select(Prediction).where(
            Prediction.id == prediction_id, Prediction.workspace_id == workspace.id
        )
    )
    if prediction is None:
        raise HTTPException(status_code=404, detail="Prediction not found in this workspace.")
    prediction.actual_failure = request.actual_failure
    db.commit()
    return {"message": "Actual outcome saved.", "prediction_id": prediction_id}


@router.get("/live-metrics")
def live_metrics(
    response: Response,
    model_name: str | None = None,
    workspace: Workspace = Depends(require_workspace),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    query = select(Prediction).where(
        Prediction.workspace_id == workspace.id,
        Prediction.actual_failure.is_not(None),
    )
    if model_name is not None:
        _, model_dir = _paths(workspace)
        metrics = _read_metrics(model_dir)
        selected = _require_available_model(model_dir, metrics, model_name)
        accepted_names = {selected.get("display_name"), selected.get("name")}
        query = query.where(Prediction.model_name.in_(accepted_names))
    predictions = db.scalars(query.order_by(Prediction.created_at)).all()
    if not predictions:
        return {
            "feedback_count": 0,
            "precision": None,
            "recall": None,
            "f1": None,
            "confusion_matrix": [[0, 0], [0, 0]],
            "trend": [],
            "drift_alert": False,
            "recall_threshold": 0.7,
        }
    from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

    actual = [int(item.actual_failure) for item in predictions]
    predicted = [int(item.predicted_failure) for item in predictions]
    matrix = confusion_matrix(actual, predicted, labels=[0, 1]).tolist()
    trends: dict[str, dict[str, int]] = {}
    for item in predictions:
        date_key = item.created_at.date().isoformat()
        counts = trends.setdefault(date_key, {"actual": [], "predicted": []})
        counts["actual"].append(int(item.actual_failure))
        counts["predicted"].append(int(item.predicted_failure))
    trend = []
    for date_key, values in trends.items():
        trend.append({
            "date": date_key,
            "recall": float(recall_score(values["actual"], values["predicted"], zero_division=0)),
            "feedback_count": len(values["actual"]),
        })
    recall = float(recall_score(actual, predicted, zero_division=0))
    return {
        "feedback_count": len(predictions),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": recall,
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "confusion_matrix": matrix,
        "trend": trend,
        "drift_alert": len(predictions) >= 5 and recall < 0.7,
        "recall_threshold": 0.7,
    }


@router.post("/retrain")
def retrain(
    workspace: Workspace = Depends(require_workspace),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    data_dir, model_dir = _paths(workspace)
    source = data_dir / "training.csv"
    if not source.exists():
        raise HTTPException(status_code=409, detail="Upload and train a dataset before retraining.")
    old_metrics = _read_metrics(model_dir)
    target = old_metrics["target_column"]
    feedback = db.scalars(
        select(Prediction).where(
            Prediction.workspace_id == workspace.id,
            Prediction.actual_failure.is_not(None),
        )
    ).all()
    additions = []
    for item in feedback:
        row = json.loads(item.input_json)
        row[target] = int(item.actual_failure)
        additions.append(row)
    feedback_frame = pd.DataFrame(additions) if additions else pd.DataFrame()
    candidate_dir = model_dir / f"candidate-{uuid4().hex}"
    try:
        new_metrics = train_workspace(source, candidate_dir, target, feedback_frame)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Could not retrain: {exc}") from exc
    old_quality = old_metrics["best_model"]["f1"]
    new_quality = new_metrics["best_model"]["f1"]
    promoted = new_quality > old_quality
    if promoted:
        (candidate_dir / "model.joblib").replace(model_dir / "model.joblib")
        (candidate_dir / "metrics.json").replace(model_dir / "metrics.json")
    import shutil

    shutil.rmtree(candidate_dir, ignore_errors=True)
    return {
        "promoted": promoted,
        "old_metrics": old_metrics["best_model"],
        "new_metrics": new_metrics["best_model"],
        "message": (
            "New model promoted because its held-out F1 is higher."
            if promoted else "Current model retained because the candidate F1 was lower."
        ),
    }
