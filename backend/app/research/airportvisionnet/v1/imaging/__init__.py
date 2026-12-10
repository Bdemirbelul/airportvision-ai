"""Mathematical image processing for RGB frames, grayscale frames, and masks.

Tensors are floating point. The documented intensity range is ``[0, 1]``.
Channel-first RGB is ``(..., 3, H, W)``. Channel-last RGB is ``(..., H, W, 3)``.
A tensor without a length-3 color axis is already grayscale. Outputs of
filters, edges, and morphology keep the spatial size of the input.
"""

from app.research.airportvisionnet.v1.imaging.color import (
    equalize_histogram,
    histogram,
    intensity_stats,
    local_contrast,
    normalize_intensity,
    rgb_to_gray,
)
from app.research.airportvisionnet.v1.imaging.components import Component, connected_components
from app.research.airportvisionnet.v1.imaging.edges import canny, laplacian, sobel
from app.research.airportvisionnet.v1.imaging.filters import bilateral_filter, gaussian_filter, gaussian_kernel1d, median_filter, temporal_smooth
from app.research.airportvisionnet.v1.imaging.morphology import (
    closing,
    dilate,
    erode,
    morphological_gradient,
    opening,
    threshold_adaptive,
    threshold_fixed,
    threshold_otsu,
)

__all__ = [
    "Component",
    "bilateral_filter",
    "canny",
    "closing",
    "connected_components",
    "dilate",
    "equalize_histogram",
    "erode",
    "gaussian_filter",
    "gaussian_kernel1d",
    "histogram",
    "intensity_stats",
    "laplacian",
    "local_contrast",
    "median_filter",
    "morphological_gradient",
    "normalize_intensity",
    "opening",
    "rgb_to_gray",
    "sobel",
    "temporal_smooth",
    "threshold_adaptive",
    "threshold_fixed",
    "threshold_otsu",
]
