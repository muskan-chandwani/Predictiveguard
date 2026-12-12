from __future__ import annotations

import io
from uuid import uuid4

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from backend.main import app


def dataset_csv() -> bytes:
    rng = np.random.default_rng(13)
    rows = 60
    labels = np.array([0] * 50 + [1] * 10)
    rng.shuffle(labels)
    air = rng.normal(300, 1, rows)
    frame = pd.DataFrame({
        "Air temperature [K]": air,
        "Torque [Nm]": rng.normal(40, 5, rows) + labels * 9,
        "Rotational speed [rpm]": rng.normal(1500, 80, rows),
        "failure": labels,
    })
    return frame.to_csv(index=False).encode()


def dataset_xlsx() -> bytes:
    frame = pd.read_csv(io.BytesIO(dataset_csv()))
    output = io.BytesIO()
    frame.to_excel(output, index=False)
    return output.getvalue()


def test_workspace_training_prediction_feedback_and_isolation():
    with TestClient(app) as client:
        _test_workspace_flow(client)


def _test_workspace_flow(client: TestClient) -> None:
    suffix = uuid4().hex[:8]
    first = client.post("/api/workspaces/register", json={
        "name": f"QA Factory Alpha {suffix}",
        "password": "secure-test-password",
    })
    assert first.status_code == 201
    token = first.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    assert client.get("/api/metrics", headers=headers).status_code == 409
    assert client.get("/api/dataset", headers=headers).json() == {"uploaded": False}
    unsafe_model = client.post(
        "/api/train",
        headers=headers,
        files={"file": ("untrusted.joblib", io.BytesIO(b"not a safe dataset"), "application/octet-stream")},
    )
    assert unsafe_model.status_code == 415
    assert "loading untrusted model files can execute code" in unsafe_model.json()["detail"]
    missing_target = client.post(
        "/api/train",
        headers=headers,
        data={"target_column": "The target column is failure"},
        files={"file": ("factory.csv", io.BytesIO(dataset_csv()), "text/csv")},
    )
    assert missing_target.status_code == 422
    assert "Available columns:" in missing_target.json()["detail"]

    trained = client.post(
        "/api/train",
        headers=headers,
        data={"target_column": "  failure  "},
        files={"file": (
            "factory.xlsx",
            io.BytesIO(dataset_xlsx()),
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )},
    )
    assert trained.status_code == 200, trained.text
    assert len(trained.json()["metrics"]["comparison"]) == 6
    assert all("cv_recall" in row for row in trained.json()["metrics"]["comparison"])
    upload_metadata = trained.json()["upload"]
    assert upload_metadata["filename"] == "factory.xlsx"
    assert upload_metadata["format"] == "XLSX"
    assert upload_metadata["rows"] == 60
    assert upload_metadata["preview"][0]["failure"] in {0, 1}
    stored_metadata = client.get("/api/dataset", headers=headers)
    assert stored_metadata.status_code == 200
    assert stored_metadata.json()["filename"] == "factory.xlsx"
    comparison = trained.json()["metrics"]["comparison"]
    selected_model = "RandomForest_ClassWeight"
    selected_metrics = next(row for row in comparison if row["display_name"] == selected_model)
    workspace_metrics = client.get("/api/metrics", headers=headers)
    assert workspace_metrics.status_code == 200
    assert selected_model in workspace_metrics.json()["available_models"]
    assert all(row["feature_importance"] for row in comparison)
    assert all(row["threshold_analysis"] for row in comparison)
    chart_help = client.post(
        "/api/assistant",
        headers=headers,
        json={"message": "Can you explain my ROC graph?", "model_name": selected_model},
    )
    assert chart_help.status_code == 200, chart_help.text
    assert "ROC-AUC" in chart_help.json()["answer"]
    assert selected_metrics["name"] in chart_help.json()["answer"]
    assert chart_help.json()["source"] == "this workspace's held-out test set"
    values = {
        "air_temperature": "300.0",
        "torque_nm": "40.0",
        "rotational_speed_rpm": "1500.0",
    }
    preview = client.post("/api/predict/preview", headers=headers, json={
        "values": values,
        "model_name": selected_model,
    })
    assert preview.status_code == 200, preview.text
    assert "id" not in preview.json()
    assert preview.json()["model_name"] == selected_model
    assert preview.json()["model_assessment"]["threshold_status"]
    assert preview.json()["model_assessment"]["validation"]["roc_auc"] == selected_metrics["roc_auc"]
    missing_sensor = client.post("/api/predict", headers=headers, json={
        "values": {"air_temperature": "300.0", "torque_nm": "40.0"},
        "model_name": selected_model,
        "record_history": False,
    })
    assert missing_sensor.status_code == 422
    assert "Rotational speed [rpm]" in missing_sensor.json()["detail"]
    invalid_model = client.post("/api/predict", headers=headers, json={
        "values": values,
        "model_name": "NotATrainedModel",
        "record_history": False,
    })
    assert invalid_model.status_code == 422
    assert client.get("/api/history", headers=headers).json()["items"] == []
    live = client.post("/api/predict", headers=headers, json={
        "values": values,
        "model_name": selected_model,
        "record_history": False,
    })
    assert live.status_code == 200, live.text
    assert "id" not in live.json()
    assert client.get("/api/history", headers=headers).json()["items"] == []
    predicted = client.post("/api/predict", headers=headers, json={
        "values": values,
        "model_name": selected_model,
    })
    assert predicted.status_code == 200, predicted.text
    assert predicted.json()["model_name"] == selected_model
    prediction_id = predicted.json()["id"]
    assert client.post(
        f"/api/history/{prediction_id}/feedback",
        headers=headers,
        json={"actual_failure": True},
    ).status_code == 200
    live_metrics = client.get(
        f"/api/live-metrics?model_name={selected_model}", headers=headers
    )
    assert live_metrics.json()["feedback_count"] == 1
    costs = client.get(
        f"/api/cost-threshold?missed_failure_cost=10&false_alarm_cost=1&model_name={selected_model}",
        headers=headers,
    )
    assert costs.status_code == 200, costs.text
    assert costs.json()["model_name"] == selected_model
    batch = client.post(
        "/api/predict/batch",
        headers=headers,
        data={"model_name": selected_model},
        files={"file": (
            "batch.csv",
            io.BytesIO(
                b"air_temperature,torque_nm,rotational_speed_rpm,failure\n"
                b"300,40,1500,0\n300,40,1500,1\n300,40,1500,0\n"
                b"300,40,1500,0\n300,40,1500,1\n"
            ),
            "text/csv",
        )},
    )
    assert batch.status_code == 200, batch.text
    assert batch.headers["x-predictiveguard-upload-filename"] == "batch.csv"
    assert batch.headers["x-predictiveguard-row-count"] == "5"
    batch_rows = pd.read_csv(io.BytesIO(batch.content))
    assert len(batch_rows) == 5
    assert batch_rows.loc[0, "model_name"] == selected_model

    second = client.post("/api/workspaces/register", json={
        "name": f"QA Factory Beta {suffix}",
        "password": "secure-test-password",
    })
    beta_headers = {"Authorization": f"Bearer {second.json()['access_token']}"}
    assert client.get("/api/history", headers=beta_headers).json()["items"] == []
    assert client.post(
        f"/api/history/{prediction_id}/feedback",
        headers=beta_headers,
        json={"actual_failure": False},
    ).status_code == 404
    assert client.delete(
        f"/api/history/{prediction_id}", headers=beta_headers
    ).status_code == 404
    assert client.delete("/api/history", headers=beta_headers).json()["deleted_count"] == 0

    deleted = client.delete(f"/api/history/{prediction_id}", headers=headers)
    assert deleted.status_code == 200
    assert deleted.json()["prediction_id"] == prediction_id
    refreshed_history = client.get("/api/history", headers=headers)
    assert refreshed_history.headers["cache-control"] == "no-store"
    assert len(refreshed_history.json()["items"]) == 5
    assert all(
        item["id"] != prediction_id
        for item in refreshed_history.json()["items"]
    )
    refreshed_metrics = client.get(
        f"/api/live-metrics?model_name={selected_model}", headers=headers
    )
    assert refreshed_metrics.headers["cache-control"] == "no-store"
    assert refreshed_metrics.json()["feedback_count"] == 0
    assert client.delete(
        f"/api/history/{prediction_id}", headers=headers
    ).status_code == 404

    clear_result = client.delete("/api/history", headers=headers)
    assert clear_result.status_code == 200
    assert clear_result.json()["deleted_count"] == 5
    assert client.get("/api/history", headers=headers).json()["items"] == []
    assert client.delete("/api/history", headers=headers).json()["deleted_count"] == 0


def test_health_and_strict_sensor_validation():
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert client.get("/api/history").status_code == 401
