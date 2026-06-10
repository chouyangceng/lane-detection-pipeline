"""Image preprocessing: multi-threshold + perspective transform."""

import cv2
import numpy as np
from typing import Tuple, Optional


class Preprocessor:
    """Preprocessing pipeline: HLS S-channel + LAB B-channel + Sobel-x + magnitude.

    Combines four binary filters for robust lane pixel extraction across
    varying lighting, shadow, and road surface conditions.
    """

    def __init__(self, s_thresh=(170, 255), sx_thresh=(20, 100),
                 b_thresh=(145, 200), mag_thresh=(30, 100)):
        self.s_thresh = s_thresh
        self.sx_thresh = sx_thresh
        self.b_thresh = b_thresh
        self.mag_thresh = mag_thresh
        self.M = None
        self.Minv = None

    # ----- thresholding -----

    def _hls_s_threshold(self, image: np.ndarray) -> np.ndarray:
        """Saturation channel (HLS) — isolates yellow lane lines well."""
        hls = cv2.cvtColor(image, cv2.COLOR_RGB2HLS)
        s = hls[:, :, 2]
        binary = np.zeros_like(s)
        binary[(s >= self.s_thresh[0]) & (s <= self.s_thresh[1])] = 1
        return binary

    def _lab_b_threshold(self, image: np.ndarray) -> np.ndarray:
        """B-channel (LAB) — better yellow extraction under shadows."""
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        b = lab[:, :, 2]
        binary = np.zeros_like(b)
        binary[(b >= self.b_thresh[0]) & (b <= self.b_thresh[1])] = 1
        return binary

    def _sobel_x_threshold(self, image: np.ndarray) -> np.ndarray:
        """Sobel-x gradient — captures vertical edges (white lines)."""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        abs_sobelx = np.abs(sobelx)
        scaled = np.uint8(255 * abs_sobelx / np.max(abs_sobelx))
        binary = np.zeros_like(scaled)
        binary[(scaled >= self.sx_thresh[0]) & (scaled <= self.sx_thresh[1])] = 1
        return binary

    def _gradient_magnitude_threshold(self, image: np.ndarray) -> np.ndarray:
        """Gradient magnitude — captures strong edges regardless of orientation."""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        mag = np.sqrt(sobelx**2 + sobely**2)
        scaled = np.uint8(255 * mag / np.max(mag))
        binary = np.zeros_like(scaled)
        binary[(scaled >= self.mag_thresh[0]) & (scaled <= self.mag_thresh[1])] = 1
        return binary

    def threshold(self, image: np.ndarray) -> np.ndarray:
        """Combine S-channel | LAB B-channel | Sobel-x | gradient magnitude."""
        binary_s = self._hls_s_threshold(image)
        binary_b = self._lab_b_threshold(image)
        binary_sx = self._sobel_x_threshold(image)
        binary_mag = self._gradient_magnitude_threshold(image)

        combined = np.zeros_like(binary_s)
        combined[(binary_s == 1) | (binary_b == 1) | (binary_sx == 1) | (binary_mag == 1)] = 1
        return combined

    def threshold_debug(self, image: np.ndarray) -> dict:
        """Return all threshold layers for visualization."""
        return {
            "s_channel": self._hls_s_threshold(image),
            "b_channel": self._lab_b_threshold(image),
            "sobel_x": self._sobel_x_threshold(image),
            "grad_mag": self._gradient_magnitude_threshold(image),
            "combined": self.threshold(image),
        }

    # ----- perspective transform -----

    def compute_perspective(self, image_shape, src=None, dst=None):
        h, w = image_shape[:2]
        if src is None:
            src = np.float32([
                [w * 0.14, h * 0.95],
                [w * 0.86, h * 0.95],
                [w * 0.56, h * 0.63],
                [w * 0.44, h * 0.63],
            ])
        if dst is None:
            offset = w * 0.25
            dst = np.float32([
                [offset, h],
                [w - offset, h],
                [w - offset, 0],
                [offset, 0],
            ])
        self.M = cv2.getPerspectiveTransform(src, dst)
        self.Minv = cv2.getPerspectiveTransform(dst, src)
        return self.M, self.Minv

    def warp(self, binary: np.ndarray) -> np.ndarray:
        if self.M is None:
            self.compute_perspective(binary.shape)
        return cv2.warpPerspective(binary, self.M, (binary.shape[1], binary.shape[0]))

    def unwarp(self, overlay: np.ndarray, output_shape) -> np.ndarray:
        if self.Minv is None:
            return overlay
        return cv2.warpPerspective(overlay, self.Minv,
                                    (output_shape[1], output_shape[0]))
