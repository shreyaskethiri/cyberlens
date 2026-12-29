"""Standalone FastAPI backend for M5 Photometric Restoration."""

from m5_standalone.api.app import app, create_app

__all__ = ["app", "create_app"]
