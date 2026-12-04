"""Flask UI for uploading a chest X-ray and seeing P(pneumonia) with outlined evidence."""

from .server import Detector, create_app, serve

__all__ = ["Detector", "create_app", "serve"]
