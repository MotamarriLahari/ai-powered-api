from datetime import datetime, timezone

from flask import Blueprint, jsonify

from app.models.model_loader import ModelLoader

health_bp = Blueprint("health", __name__)
model_loader = ModelLoader()

API_VERSION = "1.0.0"

MODEL_INFO = {
    "model_name": "EfficientNet-B3 DR Classifier",
    "input_shape": [224, 224, 3],
    "num_classes": 5,
    "classes": ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"],
    "accuracy": "87.3%",
}


@health_bp.route("/health", methods=["GET"])
def health_check():
    """Return API health status."""
    return jsonify(
        {
            "status": "healthy",
            "model_loaded": model_loader.is_loaded,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "version": API_VERSION,
        }
    ), 200


@health_bp.route("/model/info", methods=["GET"])
def model_info():
    """Return model metadata."""
    return jsonify(MODEL_INFO), 200
