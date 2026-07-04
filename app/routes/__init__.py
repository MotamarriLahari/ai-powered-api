from app.routes.health import health_bp
from app.routes.predict import predict_bp


def register_blueprints(app):
    """Register all route blueprints."""
    app.register_blueprint(health_bp)
    app.register_blueprint(predict_bp)
