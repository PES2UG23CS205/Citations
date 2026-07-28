import io
import pytest
from fastapi.testclient import TestClient
from src.api.app import app


@pytest.fixture
def client():
    return TestClient(app)


def test_health_endpoint(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert "Indexed chunks" in data["message"]


def test_upload_txt_file(client):
    file_content = b"Quantum mechanics governs subatomic particle interactions."
    response = client.post(
        "/api/v1/upload",
        files={"file": ("physics_summary.txt", io.BytesIO(file_content), "text/plain")}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["file_name"] == "physics_summary.txt"
    assert data["chunks_created"] >= 1


def test_query_endpoint(client):
    # First upload text
    file_content = b"The project budget for 2024 is set at $1.5 million dollars."
    client.post(
        "/api/v1/upload",
        files={"file": ("budget.txt", io.BytesIO(file_content), "text/plain")}
    )

    response = client.post(
        "/api/v1/query",
        json={"question": "What is the project budget for 2024?", "top_k": 3}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["question"] == "What is the project budget for 2024?"
    assert "latency_ms" in data
