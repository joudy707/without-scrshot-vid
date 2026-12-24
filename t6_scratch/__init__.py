"""T6 - NumPy-only implementations of core vision algorithms."""
from .homography import normalize_points, dlt_homography, apply_homography, reprojection_error, ransac_homography
from .warp import inverse_warp_bilinear, warp_perspective
from .morphology import erode, dilate, opening, closing
from .components import connected_components
from .template_match import ncc, ncc_score_matrix, match_template_ccoeff_normed

__all__ = [
    "normalize_points", "dlt_homography", "apply_homography", "reprojection_error",
    "ransac_homography", "inverse_warp_bilinear", "warp_perspective",
    "erode", "dilate", "opening", "closing", "connected_components",
    "ncc", "ncc_score_matrix", "match_template_ccoeff_normed",
]
