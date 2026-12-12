"""Validated public API request and response types."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class WorkspaceCredentials(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    name: str = Field(min_length=2, max_length=120, examples=["Northwind Factory"])
    password: str = Field(min_length=8, max_length=256)

    @field_validator("name")
    @classmethod
    def name_not_blank(cls, value: str) -> str:
        if not value:
            raise ValueError("Workspace name cannot be blank.")
        return value


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    workspace_id: str
    workspace_name: str


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    values: dict[str, Any] = Field(
        min_length=1,
        description="Sensor column names and values, based on the workspace's uploaded training data.",
    )
    model_name: str | None = Field(
        default=None,
        min_length=1,
        max_length=120,
        description="A trained workspace model display name from GET /api/metrics.",
    )
    record_history: bool = Field(
        default=True,
        description="Set false for live simulations that must not create prediction history rows.",
    )


class FeedbackRequest(BaseModel):
    actual_failure: bool


class AssistantRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    prediction_id: int | None = None
    model_name: str | None = Field(
        default=None, min_length=1, max_length=120,
        description="Use a trained workspace model display name.",
    )


class DatasetUploadMetadata(BaseModel):
    filename: str
    format: str
    size_bytes: int
    rows: int
    columns: list[str]
    target_column: str
    uploaded_at: str
    preview: list[dict[str, Any]]


class TrainResponse(BaseModel):
    message: str
    metrics: dict[str, Any]
    upload: DatasetUploadMetadata


class HealthResponse(BaseModel):
    status: str
    version: str


class ErrorResponse(BaseModel):
    detail: str
