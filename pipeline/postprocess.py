"""Post-processing: Kalman filter smoothing + Lane Departure Warning."""

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class LaneQuality:
    valid: bool
    confidence: float
    mean_width_m: float
    width_std_m: float
    reason: str
    source: str = "measurement"
    stale_frames: int = 0
    lateral_uncertainty_px: float = float("nan")


class LaneQualityGate:
    """Reject implausible lane geometry before it contaminates temporal state."""

    def __init__(self, min_width_m=2.5, max_width_m=4.8, max_width_std_m=1.0, samples=9):
        if not 0 < min_width_m < max_width_m or max_width_std_m <= 0 or samples < 2:
            raise ValueError("lane quality configuration is invalid")
        self.min_width_m = min_width_m
        self.max_width_m = max_width_m
        self.max_width_std_m = max_width_std_m
        self.samples = samples

    def assess(self, left_fit, right_fit, ploty, xm_per_pix) -> LaneQuality:
        y = np.linspace(float(ploty[0]), float(ploty[-1]), self.samples)
        widths = (np.polyval(right_fit, y) - np.polyval(left_fit, y)) * xm_per_pix
        if not np.all(np.isfinite(widths)):
            return LaneQuality(False, 0.0, float("nan"), float("nan"), "non-finite geometry")
        mean = float(np.mean(widths))
        std = float(np.std(widths))
        if np.any(widths <= 0):
            return LaneQuality(False, 0.0, mean, std, "lane lines cross")
        if np.any((widths < self.min_width_m) | (widths > self.max_width_m)):
            return LaneQuality(False, 0.0, mean, std, "lane width out of range")
        if std > self.max_width_std_m:
            return LaneQuality(False, 0.0, mean, std, "lane width is inconsistent")

        target = (self.min_width_m + self.max_width_m) / 2
        half_range = (self.max_width_m - self.min_width_m) / 2
        width_score = max(0.0, 1.0 - abs(mean - target) / half_range)
        stability_score = max(0.0, 1.0 - std / self.max_width_std_m)
        return LaneQuality(True, float(width_score * stability_score), mean, std, "ok")


class KalmanLaneTracker:
    """1D Kalman filter for smoothing polynomial coefficients across frames.

    Each lane line is modeled as 3 independent 1D KFs (for a, b, c in
    ax²+bx+c). This reduces temporal jitter without latency overhead.
    """

    def __init__(self, process_noise=0.01, measurement_noise=0.1, y_scale=720.0):
        if process_noise <= 0 or measurement_noise <= 0 or y_scale <= 0:
            raise ValueError("Kalman noise and coordinate scale must be positive")
        self.q = process_noise
        self.r = measurement_noise
        self.y_scale = float(y_scale)
        self._initialized = False
        self._x_left = np.zeros(3)   # [a_left, b_left, c_left]
        self._P_left = np.eye(3)
        self._x_right = np.zeros(3)
        self._P_right = np.eye(3)
        # Fixed dynamics: x_{k+1} = x_k + w  (random walk)
        self._A = np.eye(3)
        self._Q = np.eye(3) * self.q
        self._R = np.eye(3) * self.r
        self._H = np.eye(3)

    def update(self, left_fit: np.ndarray, right_fit: np.ndarray) -> tuple:
        """Kalman update step. Returns smoothed (left_fit, right_fit)."""
        left_state = self._to_normalized_state(left_fit)
        right_state = self._to_normalized_state(right_fit)
        if not self._initialized:
            self._x_left = left_state
            self._x_right = right_state
            self._initialized = True
            return left_fit.copy(), right_fit.copy()

        # Predict
        x_pred_l = self._A @ self._x_left
        P_pred_l = self._A @ self._P_left @ self._A.T + self._Q
        x_pred_r = self._A @ self._x_right
        P_pred_r = self._A @ self._P_right @ self._A.T + self._Q

        # Update left
        y_l = left_state  # measurement
        S_l = self._H @ P_pred_l @ self._H.T + self._R
        K_l = P_pred_l @ self._H.T @ np.linalg.inv(S_l)
        self._x_left = x_pred_l + K_l @ (y_l - self._H @ x_pred_l)
        self._P_left = (np.eye(3) - K_l @ self._H) @ P_pred_l

        # Update right
        y_r = right_state
        S_r = self._H @ P_pred_r @ self._H.T + self._R
        K_r = P_pred_r @ self._H.T @ np.linalg.inv(S_r)
        self._x_right = x_pred_r + K_r @ (y_r - self._H @ x_pred_r)
        self._P_right = (np.eye(3) - K_r @ self._H) @ P_pred_r

        return self._to_pixel_fit(self._x_left), self._to_pixel_fit(self._x_right)

    def predict(self) -> tuple:
        """Advance one frame without a measurement and expose the predicted lanes."""
        if not self._initialized:
            raise RuntimeError("lane tracker requires a measurement before prediction")
        self._x_left = self._A @ self._x_left
        self._P_left = self._A @ self._P_left @ self._A.T + self._Q
        self._x_right = self._A @ self._x_right
        self._P_right = self._A @ self._P_right @ self._A.T + self._Q
        return self._to_pixel_fit(self._x_left), self._to_pixel_fit(self._x_right)

    def lateral_uncertainty(self, y_fraction: float = 1.0) -> float:
        """Largest one-sigma lateral lane-boundary uncertainty at an image row.

        The tracker state uses ``u = y / y_scale`` so all three polynomial
        coefficients describe pixel-scale lateral displacement. Projecting the
        covariance with ``[u², u, 1]`` therefore produces an interpretable
        standard deviation in pixels.
        """
        if not self._initialized:
            raise RuntimeError("lane tracker requires a measurement before uncertainty")
        if not np.isfinite(y_fraction) or not 0 <= y_fraction <= 1:
            raise ValueError("y_fraction must be finite and between zero and one")
        projection = np.array([y_fraction**2, y_fraction, 1.0])
        left_variance = float(projection @ self._P_left @ projection)
        right_variance = float(projection @ self._P_right @ projection)
        return float(np.sqrt(max(left_variance, right_variance, 0.0)))

    def _to_normalized_state(self, fit: np.ndarray) -> np.ndarray:
        fit = np.asarray(fit, dtype=float)
        if fit.shape != (3,) or not np.all(np.isfinite(fit)):
            raise ValueError("lane fit must contain three finite coefficients")
        return fit * np.array([self.y_scale**2, self.y_scale, 1.0])

    def _to_pixel_fit(self, state: np.ndarray) -> np.ndarray:
        return state / np.array([self.y_scale**2, self.y_scale, 1.0])

    @property
    def uncertainty(self) -> float:
        """Combined coefficient covariance trace for diagnostics."""
        return float(np.trace(self._P_left) + np.trace(self._P_right))

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self):
        self._initialized = False
        self._x_left = np.zeros(3)
        self._x_right = np.zeros(3)
        self._P_left = np.eye(3)
        self._P_right = np.eye(3)


class LaneDepartureWarning:
    """Lane Departure Warning (LDW) based on vehicle offset and curvature.

    Classification:
        SAFE:    |offset| < 0.5m and no rapid approach to lane edge
        WARN:    0.5m <= |offset| < 1.2m (approaching lane line)
        DANGER:  |offset| >= 1.2m or curvature suggests imminent departure
    """

    WARN_THRESH = 0.5    # meters
    DANGER_THRESH = 1.2   # meters

    def __init__(self, warn_lane_width=3.7):
        self.lane_width = warn_lane_width

    def assess(self, vehicle_offset: float, curvature: float,
               speed: Optional[float] = None) -> str:
        """Return: 'SAFE', 'WARN_LEFT', 'WARN_RIGHT', 'DANGER_LEFT', 'DANGER_RIGHT'."""
        abs_offset = abs(vehicle_offset)

        if abs_offset >= self.DANGER_THRESH:
            side = "LEFT" if vehicle_offset < 0 else "RIGHT"
            return f"DANGER_{side}"

        if abs_offset >= self.WARN_THRESH:
            side = "LEFT" if vehicle_offset < 0 else "RIGHT"
            # Curvature-aware: tighter curve = lower warning threshold
            if abs(curvature) < 200 and abs_offset > self.WARN_THRESH * 0.8:
                return f"WARN_{side}"
            if abs(curvature) >= 200:
                return f"WARN_{side}"

        return "SAFE"

    @staticmethod
    def color_for_status(status: str) -> tuple:
        """BGR color for drawing."""
        if status.startswith("DANGER"):
            return (0, 0, 255)      # Red
        elif status.startswith("WARN"):
            return (0, 215, 255)    # Yellow
        return (0, 255, 0)          # Green
