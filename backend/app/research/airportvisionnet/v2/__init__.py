"""AirportVisionNet v0.2.

Query-based set detection. This package does not load YOLO weights and does
not replace the v0.1 grid detector.
"""

from app.research.airportvisionnet.v2.model import AirportVisionNetV2, AirportVisionNetV2Config

MODEL_VERSION = "0.2.1"

__all__ = ["MODEL_VERSION", "AirportVisionNetV2", "AirportVisionNetV2Config"]
