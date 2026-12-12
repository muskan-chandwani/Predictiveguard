"""Dataset validation and deterministic sensor feature engineering."""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import IO

import pandas as pd

TARGET_CANDIDATES = ("Machine failure", "failure", "failed", "target", "label")
IDENTIFIER_COLUMNS = {"udi", "product id"}
FAILURE_MODE_COLUMNS = {"twf", "hdf", "pwf", "osf", "rnf"}
TARGET_NAME = "Machine failure"
SENSOR_COLUMN_ALIASES = {
    "type": "Type",
    "machine type": "Type",
    "machine_type": "Type",
    "air temperature [k]": "Air temperature [K]",
    "air_temperature": "Air temperature [K]",
    "air_temperature_k": "Air temperature [K]",
    "process temperature [k]": "Process temperature [K]",
    "process_temperature": "Process temperature [K]",
    "process_temperature_k": "Process temperature [K]",
    "rotational speed [rpm]": "Rotational speed [rpm]",
    "rotational_speed": "Rotational speed [rpm]",
    "rotational_speed_rpm": "Rotational speed [rpm]",
    "torque [nm]": "Torque [Nm]",
    "torque": "Torque [Nm]",
    "torque_nm": "Torque [Nm]",
    "tool wear [min]": "Tool wear [min]",
    "tool_wear": "Tool wear [min]",
    "tool_wear_min": "Tool wear [min]",
}


def load_frame(
    source: str | Path | IO[bytes] | IO[str],
    file_name: str | None = None,
) -> pd.DataFrame:
    """Load a CSV or first-sheet XLSX workbook with readable parse errors."""
    source_name = file_name or (
        str(source) if isinstance(source, (str, Path)) else ""
    )
    suffix = Path(source_name).suffix.lower() if source_name else ".csv"
    if suffix not in {".csv", ".xlsx"}:
        raise ValueError("Supported dataset formats are CSV (.csv) and Excel (.xlsx).")
    try:
        if suffix == ".xlsx":
            frame = pd.read_excel(source, engine="openpyxl")
        else:
            frame = pd.read_csv(source)
    except (UnicodeDecodeError, pd.errors.ParserError, ValueError, OSError, zipfile.BadZipFile) as exc:
        file_type = "Excel workbook" if suffix == ".xlsx" else "CSV file"
        raise ValueError(f"Could not read the {file_type}: {exc}") from exc
    if frame.empty:
        raise ValueError("The uploaded CSV has no data rows.")
    frame.columns = [str(column).strip() for column in frame.columns]
    if any(not column for column in frame.columns):
        raise ValueError("Every CSV column must have a name.")
    if frame.columns.duplicated().any():
        raise ValueError("Column names must be unique.")
    return frame


def resolve_target(frame: pd.DataFrame, requested: str | None = None) -> str:
    """Return a requested target or find a conventional binary failure column."""
    if requested and requested.strip():
        cleaned = requested.strip()
        matches = [
            str(column) for column in frame.columns
            if str(column).strip().casefold() == cleaned.casefold()
        ]
        if not matches:
            raise ValueError(
                f"Target column '{cleaned}' not found. Available columns: "
                f"{_available_column_summary(frame)}."
            )
        if len(matches) > 1:
            raise ValueError(
                f"Target name '{cleaned}' is ambiguous; use a unique column name."
            )
        return matches[0]
    by_normalized_name = {column.strip().lower(): column for column in frame.columns}
    for candidate in TARGET_CANDIDATES:
        if candidate.lower() in by_normalized_name:
            return by_normalized_name[candidate.lower()]
    raise ValueError(
        "Failure target not found. Enter its exact header or use Machine failure, failure, "
        f"failed, target, or label. Available columns: {_available_column_summary(frame)}."
    )


def _available_column_summary(frame: pd.DataFrame) -> str:
    columns = [
        str(column) if len(str(column)) <= 60 else f"{str(column)[:57]}…"
        for column in frame.columns[:8]
    ]
    if len(frame.columns) > len(columns):
        columns.append(f"+{len(frame.columns) - len(columns)} more")
    return ", ".join(columns) or "(none)"


def prepare_features(frame: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series]:
    """Remove leakage columns and create deterministic, sensor-derived features."""
    frame = canonicalize_sensor_columns(frame, excluded_columns={target})
    if target not in frame.columns:
        raise ValueError(f"Target column '{target}' does not exist.")
    labels = frame[target].copy()
    feature_columns = [
        column
        for column in frame.columns
        if column != target
        and column.strip().lower() not in IDENTIFIER_COLUMNS | FAILURE_MODE_COLUMNS
    ]
    features = engineer_features(frame.loc[:, feature_columns])
    labels = labels.dropna()
    features = features.loc[labels.index]
    if features.empty:
        raise ValueError("At least one usable sensor feature is required.")
    if labels.nunique() != 2:
        raise ValueError("The failure target must contain exactly two classes.")
    try:
        numeric_labels = pd.to_numeric(labels, errors="raise")
    except (TypeError, ValueError):
        classes = sorted(labels.astype(str).unique())
        positive_markers = {"failed", "failure", "fault", "yes", "true", "positive", "1"}

        def is_failure(value: str) -> bool:
            normalized = value.strip().lower()
            if any(marker in normalized for marker in ("not fail", "no fail", "normal", "healthy")):
                return False
            return normalized in positive_markers or any(
                marker in normalized for marker in ("fail", "fault", "positive")
            )

        positive_class = next(
            (value for value in classes if is_failure(value)),
            classes[-1],
        )
        mapping = {value: int(value == positive_class) for value in classes}
        numeric_labels = labels.astype(str).map(mapping)
    distinct = sorted(numeric_labels.unique())
    if len(distinct) != 2:
        raise ValueError("The failure target must contain exactly two classes.")
    if distinct != [0, 1]:
        numeric_labels = (numeric_labels == distinct[-1]).astype(int)
    numeric_labels = numeric_labels.astype(int)
    if len(features) < 12:
        raise ValueError(
            "The target needs at least 12 complete labeled rows for training."
        )
    class_counts = numeric_labels.value_counts()
    if len(class_counts) != 2 or int(class_counts.min()) < 4:
        observed = ", ".join(
            f"{int(label)}: {int(count)}" for label, count in sorted(class_counts.items())
        )
        raise ValueError(
            "The failure target needs at least 4 samples in each class (0 and 1). "
            f"Counts found: {observed or 'no valid classes'}."
        )
    return features.reset_index(drop=True), numeric_labels.reset_index(drop=True)


def engineer_features(features: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic sensor interactions without inspecting target labels."""
    features = canonicalize_sensor_columns(features)
    normalized = {column.strip().lower(): column for column in features.columns}
    air = normalized.get("air temperature [k]")
    process = normalized.get("process temperature [k]")
    torque = normalized.get("torque [nm]")
    speed = normalized.get("rotational speed [rpm]")
    if air and process:
        features["Temperature difference [K]"] = (
            pd.to_numeric(features[process], errors="coerce")
            - pd.to_numeric(features[air], errors="coerce")
        )
    if torque and speed:
        features["Power proxy"] = (
            pd.to_numeric(features[torque], errors="coerce")
            * pd.to_numeric(features[speed], errors="coerce")
        )
    wear = normalized.get("tool wear [min]")
    if wear and torque:
        features["Wear torque interaction"] = (
            pd.to_numeric(features[wear], errors="coerce")
            * pd.to_numeric(features[torque], errors="coerce")
        )

    return features


def sensor_limits(frame: pd.DataFrame, target: str) -> list[dict[str, object]]:
    """Describe usable original feature ranges for dynamic prediction controls."""
    frame = canonicalize_sensor_columns(frame, excluded_columns={target})
    features, _ = prepare_features(frame, target)
    limits: list[dict[str, object]] = []
    originals = [
        column
        for column in frame.columns
        if column != target
        and column.strip().lower() not in IDENTIFIER_COLUMNS | FAILURE_MODE_COLUMNS
    ]
    for column in originals:
        series = features[column]
        if pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(series, errors="coerce").dropna()
            if values.empty:
                continue
            minimum, maximum = float(values.min()), float(values.max())
            limits.append({
                "name": column,
                "type": "number",
                "min": minimum,
                "max": maximum,
                "default": float(values.median()),
                "step": max((maximum - minimum) / 1000, 0.01),
            })
        else:
            choices = sorted(series.dropna().astype(str).unique().tolist())
            if choices:
                limits.append({
                    "name": column,
                    "type": "category",
                    "choices": choices,
                    "default": (
                        "M" if column.strip().lower() in {"type", "machine type"}
                        and "M" in choices else choices[0]
                    ),
                })
    return limits


def canonicalize_sensor_values(values: dict[str, object]) -> dict[str, object]:
    """Map known sensor aliases to stable feature names used by trained models."""
    normalized: dict[str, object] = {}
    for name, value in values.items():
        key = str(name).strip()
        canonical = SENSOR_COLUMN_ALIASES.get(key.casefold(), key)
        if canonical in normalized:
            raise ValueError(
                f"Multiple uploaded sensor columns map to '{canonical}'. Keep only one alias."
            )
        normalized[canonical] = value
    return normalized


def canonicalize_sensor_columns(
    frame: pd.DataFrame,
    excluded_columns: set[str] | None = None,
) -> pd.DataFrame:
    """Standardize known sensor aliases while preserving target and unrelated columns."""
    excluded = excluded_columns or set()
    rename = {
        column: SENSOR_COLUMN_ALIASES.get(str(column).strip().casefold(), str(column).strip())
        for column in frame.columns
        if column not in excluded
    }
    normalized = frame.rename(columns=rename).copy()
    if normalized.columns.duplicated().any():
        duplicates = normalized.columns[normalized.columns.duplicated()].unique().tolist()
        raise ValueError(
            "Sensor columns contain duplicate aliases: " + ", ".join(map(str, duplicates)) + "."
        )
    return normalized
