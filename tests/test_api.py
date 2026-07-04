import io
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from app import create_app

EXPECTED_MODEL_INFO = {
    "model_name": "EfficientNet-B3 DR Classifier",
    "input_shape": [224, 224, 3],
    "num_classes": 5,
    "classes": ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"],
    "accuracy": "87.3%",
}

MOCK_PREDICTION = {
    "class": 2,
    "confidence": 0.873,
}


def _make_test_image(format="PNG", filename="test.png"):
    """Create an in-memory test image for upload."""
    img = Image.new("RGB", (100, 100), color="blue")
    buf = io.BytesIO()
    img.save(buf, format=format)
    buf.seek(0)
    return buf, filename


@pytest.fixture
def client():
    app = create_app("development")
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


@pytest.fixture
def mock_model_predict():
    with patch("app.routes.predict.model_loader.predict") as mock_predict:
        mock_predict.return_value = MOCK_PREDICTION.copy()
        yield mock_predict


def test_health_returns_200_and_healthy_status(client):
    response = client.get("/health")

    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "healthy"
    assert "model_loaded" in data
    assert "timestamp" in data
    assert data["version"] == "1.0.0"


def test_model_info_returns_correct_metadata(client):
    response = client.get("/model/info")

    assert response.status_code == 200
    data = response.get_json()
    assert data == EXPECTED_MODEL_INFO


def test_predict_no_file_returns_400(client):
    response = client.post("/predict")

    assert response.status_code == 400
    data = response.get_json()
    assert "error" in data
    assert data["error"] == "No image file provided"


def test_predict_invalid_file_type_returns_400(client):
    response = client.post(
        "/predict",
        data={"image": (io.BytesIO(b"not-an-image"), "document.txt")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 400
    data = response.get_json()
    assert "error" in data
    assert "Invalid file type" in data["error"]


def test_predict_valid_image_returns_200_with_correct_structure(client, mock_model_predict):
    image_buf, filename = _make_test_image()

    response = client.post(
        "/predict",
        data={"image": (image_buf, filename)},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    data = response.get_json()

    assert set(data.keys()) == {"predicted_class", "severity", "confidence", "processing_time"}
    assert data["predicted_class"] == MOCK_PREDICTION["class"]
    assert data["severity"] == "Moderate DR"
    assert data["confidence"] == pytest.approx(87.3, rel=1e-2)
    assert isinstance(data["processing_time"], (int, float))
    assert data["processing_time"] >= 0

    mock_model_predict.assert_called_once()
    preprocessed = mock_model_predict.call_args[0][0]
    assert preprocessed.shape == (1, 224, 224, 3)
    assert preprocessed.dtype == np.float32
