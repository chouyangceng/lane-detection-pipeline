"""Sliding window lane detection with polynomial fitting."""

import cv2
import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass


@dataclass
class LaneLines:
    left_fit: np.ndarray
    right_fit: np.ndarray
    left_fitx: np.ndarray
    right_fitx: np.ndarray
    ploty: np.ndarray
    left_curvature: float
    right_curvature: float
    vehicle_offset: float
    # Raw pixel data for classification
    left_x: np.ndarray = None
    left_y: np.ndarray = None
    right_x: np.ndarray = None
    right_y: np.ndarray = None
    # Debug data
    left_base: int = 0
    right_base: int = 0
    histogram: np.ndarray = None
    windows: list = None


class SlidingWindowDetector:
    """Sliding window histogram search for lane pixels."""

    def __init__(self, n_windows=9, margin=100, min_pix=50,
                 ym_per_pix=30/720, xm_per_pix=3.7/700):
        self.n_windows = n_windows
        self.margin = margin
        self.min_pix = min_pix
        self.ym_per_pix = ym_per_pix
        self.xm_per_pix = xm_per_pix

    def detect(self, binary_warped: np.ndarray) -> Optional[LaneLines]:
        h, w = binary_warped.shape
        histogram = np.sum(binary_warped[h // 2:, :], axis=0)
        midpoint = w // 2
        left_base = np.argmax(histogram[:midpoint])
        right_base = np.argmax(histogram[midpoint:]) + midpoint

        window_height = h // self.n_windows
        nonzero = binary_warped.nonzero()
        nonzero_y, nonzero_x = np.array(nonzero[0]), np.array(nonzero[1])

        left_current, right_current = left_base, right_base
        left_lane_inds, right_lane_inds = [], []
        windows_debug = []

        for win in range(self.n_windows):
            win_y_low = h - (win + 1) * window_height
            win_y_high = h - win * window_height

            win_left_x_low = left_current - self.margin
            win_left_x_high = left_current + self.margin
            win_right_x_low = right_current - self.margin
            win_right_x_high = right_current + self.margin

            windows_debug.append((
                win_left_x_low, win_y_low, win_left_x_high, win_y_high,
                win_right_x_low, win_y_low, win_right_x_high, win_y_high,
            ))

            good_left = (
                (nonzero_y >= win_y_low) & (nonzero_y < win_y_high)
                & (nonzero_x >= win_left_x_low) & (nonzero_x < win_left_x_high)
            ).nonzero()[0]
            good_right = (
                (nonzero_y >= win_y_low) & (nonzero_y < win_y_high)
                & (nonzero_x >= win_right_x_low) & (nonzero_x < win_right_x_high)
            ).nonzero()[0]

            left_lane_inds.append(good_left)
            right_lane_inds.append(good_right)

            if len(good_left) > self.min_pix:
                left_current = int(np.mean(nonzero_x[good_left]))
            if len(good_right) > self.min_pix:
                right_current = int(np.mean(nonzero_x[good_right]))

        left_inds = np.concatenate(left_lane_inds) if left_lane_inds else np.array([])
        right_inds = np.concatenate(right_lane_inds) if right_lane_inds else np.array([])

        if len(left_inds) < self.min_pix or len(right_inds) < self.min_pix:
            return None

        left_x, left_y = nonzero_x[left_inds], nonzero_y[left_inds]
        right_x, right_y = nonzero_x[right_inds], nonzero_y[right_inds]

        left_fit = np.polyfit(left_y, left_x, 2)
        right_fit = np.polyfit(right_y, right_x, 2)

        ploty = np.linspace(0, h - 1, h)
        left_fitx = left_fit[0] * ploty**2 + left_fit[1] * ploty + left_fit[2]
        right_fitx = right_fit[0] * ploty**2 + right_fit[1] * ploty + right_fit[2]

        y_eval = h - 1
        left_curv = self._curvature(left_fit, y_eval)
        right_curv = self._curvature(right_fit, y_eval)

        lane_center = (left_fitx[-1] + right_fitx[-1]) / 2
        vehicle_offset = (w / 2 - lane_center) * self.xm_per_pix

        return LaneLines(
            left_fit=left_fit, right_fit=right_fit,
            left_fitx=left_fitx, right_fitx=right_fitx, ploty=ploty,
            left_curvature=left_curv, right_curvature=right_curv,
            vehicle_offset=vehicle_offset,
            left_x=left_x, left_y=left_y, right_x=right_x, right_y=right_y,
            left_base=left_base, right_base=right_base,
            histogram=histogram, windows=windows_debug,
        )

    def _curvature(self, fit, y_eval):
        A, B, _ = fit
        if abs(A) < 1e-9:
            return 1e6  # nearly straight → very large radius
        y = y_eval * self.ym_per_pix
        return min(((1 + (2 * A * y + B)**2)**1.5) / abs(2 * A), 1e6)
