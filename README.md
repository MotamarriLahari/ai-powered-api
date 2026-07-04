# AI-Powered REST API — Diabetic Retinopathy Detection

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.1.0-000000?style=flat-square&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18.1-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat-square&logo=docker&logoColor=white)](https://www.docker.com/)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

A production-ready REST API that classifies **diabetic retinopathy (DR) severity** from fundus eye images using deep learning. Upload a retinal scan, receive an instant severity prediction with confidence score — no ML expertise required on the client side.

---

## Overview

Diabetic retinopathy is a leading cause of blindness worldwide. Early detection through regular eye screening can prevent vision loss, but specialist review of fundus images is time-consuming and not always available — especially in rural or underserved regions.

This API bridges that gap by exposing a trained **EfficientNet-B3 classifier** as a simple HTTP service. Healthcare platforms, telemedicine apps, and screening workflows can integrate DR screening into their pipelines with a single `POST` request.

**Real-world use cases:**

- **Telemedicine platforms** — automated pre-screening before specialist referral
- **Mobile health apps** — on-device camera uploads routed to cloud inference
- **Hospital EHR integration** — batch processing of screening program images
- **Research pipelines** — standardized inference endpoint for clinical studies

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| API Framework | Flask 3.1 + Flask-CORS |
| ML Inference | TensorFlow / Keras 2.18 |
| Image Processing | Pillow + NumPy |
| Configuration | python-dotenv |
| Production Server | Gunicorn (2 workers) |
| Containerization | Docker + Docker Compose |
| Testing | pytest |

---

## Project Structure

```
ai-powered-api/
├── app/
│   ├── __init__.py              # Application factory, CORS, error handlers
│   ├── routes/
│   │   ├── health.py            # Health & model info endpoints
│   │   └── predict.py           # Prediction endpoint
│   ├── models/
│   │   └── model_loader.py      # Singleton Keras model loader
│   └── utils/
│       └── image_preprocessor.py  # Image resize, normalize, batch prep
├── ml_models/                   # Trained .h5 model files
├── tests/
│   └── test_api.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── config.py
├── run.py
└── .env
```

---

## API Endpoints

| Method | Endpoint | Description | Request | Response |
|--------|----------|-------------|---------|----------|
| `GET` | `/health` | Service health check | — | `status`, `model_loaded`, `timestamp`, `version` |
| `GET` | `/model/info` | Model metadata | — | `model_name`, `input_shape`, `num_classes`, `classes`, `accuracy` |
| `POST` | `/predict` | DR severity prediction | `multipart/form-data` with `image` field (PNG/JPG/JPEG, max 16 MB) | `predicted_class`, `severity`, `confidence`, `processing_time` |

### Severity Classes

| Class | Label |
|-------|-------|
| 0 | No DR |
| 1 | Mild DR |
| 2 | Moderate DR |
| 3 | Severe DR |
| 4 | Proliferative DR |

---

## Sample Response

**`POST /predict` — Success (200)**

```json
{
  "predicted_class": 2,
  "severity": "Moderate DR",
  "confidence": 87.3,
  "processing_time": 142.58
}
```

**`GET /health` — Success (200)**

```json
{
  "status": "healthy",
  "model_loaded": true,
  "timestamp": "2026-07-04T09:30:00.123456+00:00",
  "version": "1.0.0"
}
```

**`POST /predict` — Error (400)**

```json
{
  "error": "Invalid file type. Allowed extensions: jpeg, jpg, png"
}
```

---

## Getting Started

### Prerequisites

- Python 3.10+
- pip
- Docker & Docker Compose *(optional, recommended for production)*

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/ai-powered-api.git
cd ai-powered-api
```

### 2. Add the model

Place your trained Keras model at:

```
ml_models/dr_model.h5
```

### 3. Configure environment

Create a `.env` file in the project root:

```env
FLASK_ENV=development
SECRET_KEY=your-secret-key
MODEL_PATH=ml_models/dr_model.h5
DEBUG=true
ALLOWED_EXTENSIONS=png,jpg,jpeg
MAX_CONTENT_LENGTH=16777216
```

---

## Local Development

```bash
# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt

# Run the development server
python run.py
```

The API is available at **http://localhost:5000**.

### Run tests

```bash
pytest tests/ -v
```

---

## Docker Deployment

```bash
# Build and start the container
docker-compose up --build

# Run in detached mode
docker-compose up -d --build
```

The `ml_models/` directory is mounted as a volume, so you can swap model files without rebuilding the image. Gunicorn serves the app with 2 workers on port 5000.

---

## Example Requests

### cURL

```bash
# Health check
curl http://localhost:5000/health

# Model information
curl http://localhost:5000/model/info

# Predict DR severity
curl -X POST http://localhost:5000/predict \
  -F "image=@/path/to/retinal_scan.jpg"
```

### Python (`requests`)

```python
import requests

BASE_URL = "http://localhost:5000"

# Health check
health = requests.get(f"{BASE_URL}/health")
print(health.json())

# Predict
with open("retinal_scan.jpg", "rb") as f:
    response = requests.post(
        f"{BASE_URL}/predict",
        files={"image": ("retinal_scan.jpg", f, "image/jpeg")},
    )

result = response.json()
print(f"Severity:  {result['severity']}")
print(f"Confidence: {result['confidence']}%")
print(f"Latency:   {result['processing_time']} ms")
```

---

## Model Information

| Property | Value |
|----------|-------|
| **Architecture** | EfficientNet-B3 |
| **Task** | 5-class diabetic retinopathy classification |
| **Input Shape** | 224 × 224 × 3 (RGB) |
| **Output** | Softmax probabilities over 5 severity classes |
| **Validation Accuracy** | 87.3% |
| **Preprocessing** | Resize → normalize to [0, 1] → batch dimension |
| **Format** | Keras `.h5` |

The model is loaded once at startup via a **singleton `ModelLoader`**, keeping inference fast across concurrent requests without reloading weights per call.

---

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `FLASK_ENV` | `development` | Flask environment (`development` / `production`) |
| `MODEL_PATH` | `ml_models/dr_model.h5` | Path to the Keras model file |
| `SECRET_KEY` | — | Flask secret key |
| `DEBUG` | `false` | Enable Flask debug mode |
| `ALLOWED_EXTENSIONS` | `png,jpg,jpeg` | Comma-separated allowed upload types |
| `MAX_CONTENT_LENGTH` | `16777216` | Max upload size in bytes (16 MB) |

---

## License

This project is licensed under the MIT License.

---

## Author

Built as a portfolio project demonstrating end-to-end ML deployment — from model serving and image preprocessing to Dockerized production infrastructure and automated API testing.
