import logging
import os

import numpy as np

logger = logging.getLogger(__name__)


class ModelLoader:
    """Singleton loader for a Keras .h5 model."""

    _instance = None

    def __new__(cls, model_path=None):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._model_path = model_path or os.getenv(
                "MODEL_PATH", "ml_models/dr_model.h5"
            )
            cls._instance._model = None
        return cls._instance

    def load_model(self):
        """Load the Keras model from disk. Called once; subsequent calls return cached model."""
        if self._model is not None:
            return self._model

        if not os.path.exists(self._model_path):
            raise FileNotFoundError(f"Model file not found: {self._model_path}")

        from tensorflow.keras.models import load_model

        self._model = load_model(self._model_path)
        logger.info("Model loaded successfully from %s", self._model_path)
        return self._model

    def get_model(self):
        """Return the loaded model, loading it first if necessary."""
        if self._model is None:
            self.load_model()
        return self._model

    @property
    def is_loaded(self):
        """Return True if the model is loaded in memory."""
        return self._model is not None

    def predict(self, input_data):
        """Run inference on preprocessed input."""
        model = self.get_model()
        predictions = model.predict(input_data)
        result = np.array(predictions)

        if result.ndim == 1 or result.shape[-1] == 1:
            confidence = float(result.flatten()[0])
            predicted_class = int(confidence >= 0.5)
        else:
            predicted_class = int(np.argmax(result, axis=-1)[0])
            confidence = float(np.max(result, axis=-1)[0])

        return {
            "class": predicted_class,
            "confidence": confidence,
            "input_shape": list(np.array(input_data).shape),
        }
