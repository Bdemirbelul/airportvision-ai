"""AirportVisionNet v1.

Training is locked. Build a profile with ``build("base" | "large" | "xl")``.
The package does not load production weights or historical checkpoints.
"""

from app.research.airportvisionnet.v1.model import AirportVisionNetV1, parameter_count
from app.research.airportvisionnet.v1.registry import build
from app.research.airportvisionnet.v1.safety import TrainingNotAuthorized, require_training_authorization

__all__ = [
    "AirportVisionNetV1",
    "TrainingNotAuthorized",
    "build",
    "parameter_count",
    "require_training_authorization",
]
