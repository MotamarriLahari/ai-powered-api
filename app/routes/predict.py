import time

from flask import Blueprint, current_app, jsonify, request

from app.models.model_loader import ModelLoader
from app.utils.image_preprocessor import preprocess_image

predict_bp = Blueprint("predict", __name__)
model_loader = ModelLoader()

DR_SEVERITY_LABELS = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR",
}


def _allowed_file(filename):
    if "." not in filename:
        return False
    extension = filename.rsplit(".", 1)[1].lower()
    return extension in current_app.config["ALLOWED_EXTENSIONS"]


@predict_bp.route("/predict", methods=["POST"])
def predict():
    """Accept an image and return diabetic retinopathy severity prediction."""
    start_time = time.perf_counter()

    if "image" not in request.files:
        return jsonify({"error": "No image file provided"}), 400

    image_file = request.files["image"]
    if image_file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    if not _allowed_file(image_file.filename):
        allowed = ", ".join(sorted(current_app.config["ALLOWED_EXTENSIONS"]))
        return jsonify({"error": f"Invalid file type. Allowed extensions: {allowed}"}), 400

    try:
        processed = preprocess_image(image_file)
        result = model_loader.predict(processed)

        predicted_class = int(result["class"])
        raw_confidence = float(result["confidence"])
        confidence = round(raw_confidence * 100, 2) if raw_confidence <= 1 else round(raw_confidence, 2)
        severity = DR_SEVERITY_LABELS.get(predicted_class, "Unknown")
        processing_time = round((time.perf_counter() - start_time) * 1000, 2)

        return jsonify(
            {
                "predicted_class": predicted_class,
                "severity": severity,
                "confidence": confidence,
                "processing_time": processing_time,
            }
        ), 200

    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 500
    except (ValueError, OSError) as exc:
        return jsonify({"error": f"Invalid image file: {exc}"}), 400
    except Exception as exc:
        return jsonify({"error": "Prediction failed", "details": str(exc)}), 500
