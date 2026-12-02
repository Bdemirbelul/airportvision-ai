"""Standalone AirportVisionNet.

This package does not import Ultralytics and does not load YOLO weights.
The production detector remains YOLO11m.
"""

MODEL_VERSION = "airportvisionnet-0.1.0"

from app.research.airportvisionnet.model import AirportVisionNet, AirportVisionNetConfig

__all__ = ["MODEL_VERSION", "AirportVisionNet", "AirportVisionNetConfig"]
