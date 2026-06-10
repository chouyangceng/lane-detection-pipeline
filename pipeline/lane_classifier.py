"""Lane type classification: solid vs dashed line detection.

Analyzes the pixel distribution along the polynomial fit to determine
whether a lane line is solid or dashed. Dashed lines have gaps where
no lane pixels are detected.
"""

import numpy as np
from typing import Tuple


class LaneClassifier:
    """Classify lane lines as solid, dashed, or unknown based on pixel continuity.

    Method: divides the fitted line into segments along y, checks what
    fraction of segments contain lane pixels above a threshold.
    """

    def __init__(self, n_segments: int = 15, fill_ratio_threshold: float = 0.55):
        """
        Args:
            n_segments: number of y-segments to check
            fill_ratio_threshold: ratio above which a line is "solid"
        """
        self.n_segments = n_segments
        self.threshold = fill_ratio_threshold

    def classify(self, lane_x_pixels: np.ndarray, lane_y_pixels: np.ndarray,
                 image_height: int) -> Tuple[str, float, np.ndarray]:
        """Returns: type ('solid'/'dashed'/'unknown'), fill_ratio, segment_fills.

        Args:
            lane_x_pixels: detected lane pixel x-coordinates
            lane_y_pixels: detected lane pixel y-coordinates
            image_height: height of the warped image
        """
        if len(lane_x_pixels) < 10:
            return "unknown", 0.0, np.zeros(self.n_segments)

        seg_height = image_height / self.n_segments
        segment_fills = np.zeros(self.n_segments, dtype=bool)

        for i in range(self.n_segments):
            y_lo = i * seg_height
            y_hi = (i + 1) * seg_height
            mask = (lane_y_pixels >= y_lo) & (lane_y_pixels < y_hi)
            # At least some minimum pixels in this segment
            segment_fills[i] = np.sum(mask) >= 3

        fill_ratio = np.mean(segment_fills)

        if fill_ratio >= self.threshold:
            return "solid", fill_ratio, segment_fills
        elif fill_ratio >= 0.15:
            return "dashed", fill_ratio, segment_fills
        return "unknown", fill_ratio, segment_fills

    def classify_both(self, left_x, left_y, right_x, right_y, height) -> dict:
        """Classify both left and right lanes."""
        left_type, left_ratio, left_segs = self.classify(left_x, left_y, height)
        right_type, right_ratio, right_segs = self.classify(right_x, right_y, height)
        return {
            "left": {"type": left_type, "fill_ratio": left_ratio, "segments": left_segs},
            "right": {"type": right_type, "fill_ratio": right_ratio, "segments": right_segs},
        }
