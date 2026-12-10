"""Airport-context features. None of these are wired into the detector.

Inference-time context may use predicted boxes, authorized camera metadata, or
pixels. It must not use ground-truth boxes or classes. A missing aircraft
prediction is a missing feature, not a distance of zero. None of these names
are inputs to the detector.
"""

from __future__ import annotations

SINGLE_IMAGE = (
    "normalized_center_x",
    "normalized_center_y",
    "normalized_width",
    "normalized_height",
    "log_aspect_ratio",
    "relative_object_size",
    "relative_aircraft_distance",
    "relative_aircraft_angle",
    "predicted_equipment_to_aircraft",
    "local_object_density",
)

CAMERA_OR_SCENE = (
    "stand_occupancy",
    "apron_runway_taxiway_region",
    "camera_perspective",
    "distance_in_metres",
)

VIDEO_TRACKING = (
    "temporal_motion",
    "trajectory",
    "object_orientation_from_track",
)

ADDITIONAL_ANNOTATION = (
    "verified_equipment_to_aircraft_link",
    "verified_stand_id",
)

RISKS = (
    "camera_id_shortcut",
    "sequence_memorization",
    "using_ground_truth_boxes_as_context",
    "replacing_appearance_with_layout_priors",
)
