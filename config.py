import os

from dotenv import load_dotenv

load_dotenv()


def _env_bool(name, default=False):
    return os.getenv(name, str(default)).lower() in ("true", "1", "yes")


class Config:
    """Base configuration."""

    SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret-key")
    DEBUG = _env_bool("DEBUG", False)
    MAX_CONTENT_LENGTH = int(os.getenv("MAX_CONTENT_LENGTH", 16 * 1024 * 1024))
    ALLOWED_EXTENSIONS = {
        ext.strip().lower()
        for ext in os.getenv("ALLOWED_EXTENSIONS", "png,jpg,jpeg").split(",")
    }
    MODEL_PATH = os.getenv("MODEL_PATH", "ml_models/dr_model.h5")


class DevelopmentConfig(Config):
    """Development configuration."""

    DEBUG = _env_bool("DEBUG", True)


class ProductionConfig(Config):
    """Production configuration."""

    DEBUG = _env_bool("DEBUG", False)


config = {
    "development": DevelopmentConfig,
    "production": ProductionConfig,
    "default": DevelopmentConfig,
}
