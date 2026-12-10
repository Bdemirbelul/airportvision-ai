"""Classical motion. None of these routines emit object detections."""

from app.research.airportvisionnet.v1.motion.background import ExponentialBackground, RunningAverageBackground
from app.research.airportvisionnet.v1.motion.camera import CameraMotion, estimate_camera_motion, register_frame
from app.research.airportvisionnet.v1.motion.difference import MotionHistory, MotionMask, frame_difference, three_frame_difference
from app.research.airportvisionnet.v1.motion.flow import FlowField, dense_flow, lucas_kanade, pyramidal_lucas_kanade

__all__ = [
    "CameraMotion",
    "ExponentialBackground",
    "FlowField",
    "MotionHistory",
    "MotionMask",
    "RunningAverageBackground",
    "dense_flow",
    "estimate_camera_motion",
    "frame_difference",
    "lucas_kanade",
    "pyramidal_lucas_kanade",
    "register_frame",
    "three_frame_difference",
]
