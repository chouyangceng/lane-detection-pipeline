"""Advanced lane detection pipeline with Kalman smoothing and LDW.

Reference: "Advanced Lane Finding" — Udacity Self-Driving Car Nanodegree approach.

Usage:
    python lane_detector.py <image_path>
    python lane_detector.py --video <video_path>
    python demo.py                 # synthetic highway demo
"""

import copy
from dataclasses import replace

import cv2
import numpy as np
from typing import Optional, Tuple

from pipeline import (Preprocessor, SlidingWindowDetector, KalmanLaneTracker,
                       LaneDepartureWarning, LaneClassifier, LaneQuality, LaneQualityGate,
                       save_calibration, load_calibration)
from pipeline.detect import LaneLines


class LaneDetector:
    """Full pipeline: preprocess → detect → track → classify → warn."""

    def __init__(
        self,
        n_windows: int = 9,
        margin: int = 100,
        min_pix: int = 50,
        ym_per_pix: float = 30 / 720,
        xm_per_pix: float = 3.7 / 700,
        max_missed_frames: int = 3,
        fallback_decay: float = 0.6,
    ):
        if (
            not isinstance(max_missed_frames, int)
            or isinstance(max_missed_frames, bool)
            or max_missed_frames < 0
        ):
            raise ValueError("max_missed_frames must be a non-negative integer")
        if not 0 < fallback_decay <= 1:
            raise ValueError("fallback_decay must be between zero and one")
        self.preprocessor = Preprocessor()
        self.detector = SlidingWindowDetector(
            n_windows=n_windows, margin=margin, min_pix=min_pix,
            ym_per_pix=ym_per_pix, xm_per_pix=xm_per_pix,
        )
        self.kalman = KalmanLaneTracker()
        self.ldw = LaneDepartureWarning()
        self.classifier = LaneClassifier()
        self.quality_gate = LaneQualityGate()
        self.last_quality = None
        self.max_missed_frames = max_missed_frames
        self.fallback_decay = float(fallback_decay)
        self._missed_frames = 0
        self._last_lanes = None
        self._last_measured_quality = None

    def detect(self, image: np.ndarray, use_kalman: bool = True) -> Optional[LaneLines]:
        """Full pipeline: threshold → warp → sliding window → Kalman smooth."""
        binary = self.preprocessor.threshold(image)
        warped = self.preprocessor.warp(binary)
        lanes = self.detector.detect(warped)

        rejection_reason = "no lane pixels"
        if lanes is not None:
            self.last_quality = self.quality_gate.assess(
                lanes.left_fit, lanes.right_fit, lanes.ploty, self.detector.xm_per_pix
            )
            if not self.last_quality.valid:
                rejection_reason = self.last_quality.reason
                lanes = None

        if lanes is None:
            return self._temporal_fallback(warped.shape, rejection_reason, use_kalman)

        if lanes is not None and use_kalman:
            left_sm, right_sm = self.kalman.update(lanes.left_fit, lanes.right_fit)
            lanes.left_fit = left_sm
            lanes.right_fit = right_sm
            self._refresh_derived_metrics(lanes, warped.shape)
            self.last_quality = self.quality_gate.assess(
                lanes.left_fit, lanes.right_fit, lanes.ploty, self.detector.xm_per_pix
            )
            if self.kalman.initialized:
                self.last_quality = replace(
                    self.last_quality,
                    lateral_uncertainty_px=self.kalman.lateral_uncertainty(),
                )

        self._missed_frames = 0
        self._last_lanes = copy.deepcopy(lanes)
        self._last_measured_quality = self.last_quality
        return lanes

    def _temporal_fallback(
        self,
        image_shape: tuple,
        reason: str,
        use_kalman: bool,
    ) -> Optional[LaneLines]:
        """Bridge short dropouts, then fail closed when the stale-frame budget expires."""
        can_predict = (
            use_kalman
            and self._last_lanes is not None
            and self._last_measured_quality is not None
            and self.max_missed_frames > 0
            and self.kalman.initialized
        )
        if not can_predict:
            self.last_quality = LaneQuality(False, 0.0, float("nan"), float("nan"), reason)
            return None

        self._missed_frames += 1
        if self._missed_frames > self.max_missed_frames:
            previous = self._last_measured_quality
            self.last_quality = LaneQuality(
                False,
                0.0,
                previous.mean_width_m,
                previous.width_std_m,
                "temporal fallback expired",
                source="prediction",
                stale_frames=self._missed_frames,
            )
            return None

        left_fit, right_fit = self.kalman.predict()
        fallback = copy.deepcopy(self._last_lanes)
        fallback.left_fit = left_fit
        fallback.right_fit = right_fit
        # Raw pixels and windows belong to the old measurement and must not be
        # presented as current evidence or reused for lane-mark classification.
        fallback.left_x = fallback.left_y = None
        fallback.right_x = fallback.right_y = None
        fallback.histogram = None
        fallback.windows = None
        self._refresh_derived_metrics(fallback, image_shape)
        geometry = self.quality_gate.assess(
            fallback.left_fit,
            fallback.right_fit,
            fallback.ploty,
            self.detector.xm_per_pix,
        )
        confidence = self._last_measured_quality.confidence * (
            self.fallback_decay**self._missed_frames
        )
        self.last_quality = LaneQuality(
            False,
            float(confidence),
            geometry.mean_width_m,
            geometry.width_std_m,
            f"temporal fallback: {reason}",
            source="prediction",
            stale_frames=self._missed_frames,
            lateral_uncertainty_px=self.kalman.lateral_uncertainty(),
        )
        self._last_lanes = copy.deepcopy(fallback)
        return fallback

    def _refresh_derived_metrics(self, lanes: LaneLines, image_shape: tuple) -> None:
        """Recompute geometry after temporal smoothing changes polynomial fits."""
        lanes.left_fitx = np.polyval(lanes.left_fit, lanes.ploty)
        lanes.right_fitx = np.polyval(lanes.right_fit, lanes.ploty)
        y_eval = float(lanes.ploty[-1])
        lanes.left_curvature = self.detector._curvature(lanes.left_fit, y_eval)
        lanes.right_curvature = self.detector._curvature(lanes.right_fit, y_eval)
        lane_center = (lanes.left_fitx[-1] + lanes.right_fitx[-1]) / 2
        lanes.vehicle_offset = (image_shape[1] / 2 - lane_center) * self.detector.xm_per_pix

    def detect_with_debug(self, image: np.ndarray) -> dict:
        """Return all intermediate results for visualization."""
        thresholds = self.preprocessor.threshold_debug(image)
        warped = self.preprocessor.warp(thresholds["combined"])
        lanes = self.detector.detect(warped)
        return {
            "thresholds": thresholds,
            "warped": warped,
            "lanes": lanes,
        }

    # ----- visualization -----

    def draw_lane(self, image: np.ndarray, lanes: LaneLines) -> np.ndarray:
        """Project detected lane polygon back onto original image."""
        h, w = image.shape[:2]
        overlay = np.zeros_like(image)
        pts_left = np.array([np.vstack([lanes.left_fitx, lanes.ploty]).T], dtype=np.int32)
        pts_right = np.array([np.flipud(np.vstack([lanes.right_fitx, lanes.ploty]).T)], dtype=np.int32)
        pts = np.hstack((pts_left, pts_right))
        cv2.fillPoly(overlay, [pts], (0, 255, 0))
        overlay = self.preprocessor.unwarp(overlay, image.shape)
        return cv2.addWeighted(image, 1.0, overlay, 0.35, 0)

    def draw_info(self, image: np.ndarray, lanes: LaneLines,
                  lane_types: dict = None) -> np.ndarray:
        """Overlay curvature, offset, LDW status, and lane types."""
        cur = (lanes.left_curvature + lanes.right_curvature) / 2
        side = "left" if lanes.vehicle_offset < 0 else "right"
        status = self.ldw.assess(lanes.vehicle_offset, cur)
        color = self.ldw.color_for_status(status)
        display_status = status
        if self.last_quality is not None and self.last_quality.source == "prediction":
            display_status = f"PREDICTED_{status}"
            color = (0, 215, 255)

        cv2.putText(image, f"Curvature: {cur:.0f} m", (50, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.putText(image, f"Offset: {abs(lanes.vehicle_offset):.2f} m {side} of center",
                    (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.putText(image, f"LDW: {display_status}", (50, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        if self.last_quality is not None:
            quality_text = (
                f"Lane: {self.last_quality.source}  "
                f"confidence={self.last_quality.confidence:.0%}"
            )
            cv2.putText(image, quality_text, (50, 180),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            if np.isfinite(self.last_quality.lateral_uncertainty_px):
                cv2.putText(
                    image,
                    f"Tracking uncertainty: +/-{self.last_quality.lateral_uncertainty_px:.1f} px",
                    (50, 210),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                )

        # Lane type info
        if lane_types:
            lt = lane_types.get("left", {}).get("type", "?")
            rt = lane_types.get("right", {}).get("type", "?")
            lr = lane_types.get("left", {}).get("fill_ratio", 0)
            rr = lane_types.get("right", {}).get("fill_ratio", 0)
            cv2.putText(image, f"Left: {lt} ({lr:.0%})  Right: {rt} ({rr:.0%})",
                        (50, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

        return image

    def classify_lanes(self, lanes: LaneLines) -> dict:
        """Classify lane types from detected LaneLines using pixel data."""
        if lanes.left_x is not None and lanes.right_x is not None:
            h = int(max(lanes.ploty)) if lanes.ploty is not None else 720
            return self.classifier.classify_both(
                lanes.left_x, lanes.left_y,
                lanes.right_x, lanes.right_y, h,
            )
        return {"left": {"type": "unknown", "fill_ratio": 0},
                "right": {"type": "unknown", "fill_ratio": 0}}

    def draw_debug(self, image: np.ndarray, debug_data: dict) -> np.ndarray:
        """Generate a comprehensive debug visualization panel."""
        thresholds = debug_data["thresholds"]
        warped = debug_data["warped"]
        lanes = debug_data["lanes"]

        # Build a 2x3 subplot-style debug image
        h, w = image.shape[:2]
        dh, dw = h // 2, w // 3

        def _to_bgr(binary):
            return cv2.cvtColor((binary * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

        panels = [
            ("S-Channel (HLS)", _to_bgr(thresholds["s_channel"])),
            ("LAB B-Channel", _to_bgr(thresholds["b_channel"])),
            ("Sobel-X Gradient", _to_bgr(thresholds["sobel_x"])),
            ("Combined Binary", _to_bgr(thresholds["combined"])),
            ("Bird's-eye Warped", _to_bgr(warped)),
            ("Sliding Windows", self._draw_windows_debug(warped, lanes) if lanes else _to_bgr(warped)),
        ]

        result = np.zeros((h, w, 3), dtype=np.uint8)
        for idx, (title, panel) in enumerate(panels):
            row, col = idx // 3, idx % 3
            p_resized = cv2.resize(panel, (dw, dh))
            cv2.putText(p_resized, title, (5, 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            result[row*dh:(row+1)*dh, col*dw:(col+1)*dw] = p_resized

        return result

    def _draw_windows_debug(self, warped: np.ndarray, lanes: LaneLines) -> np.ndarray:
        """Draw sliding windows and lane pixels on the warped view."""
        out = np.dstack((warped, warped, warped)) * 255
        out = out.astype(np.uint8)

        if lanes.windows:
            for wl, yl, wh, yh, wr_l, _, wr_h, _ in lanes.windows:
                cv2.rectangle(out, (wl, yl), (wh, yh), (0, 255, 0), 2)
                cv2.rectangle(out, (wr_l, yl), (wr_h, yh), (0, 255, 0), 2)

        if lanes.left_fitx is not None and lanes.right_fitx is not None:
            pts_l = np.array([np.vstack([lanes.left_fitx, lanes.ploty]).T], dtype=np.int32)
            pts_r = np.array([np.vstack([lanes.right_fitx, lanes.ploty]).T], dtype=np.int32)
            cv2.polylines(out, pts_l, False, (255, 255, 0), 3)
            cv2.polylines(out, pts_r, False, (255, 255, 0), 3)

        return out


# --- Standalone CLI ---
if __name__ == "__main__":
    import sys
    import argparse

    parser = argparse.ArgumentParser(description="Lane Detection Pipeline")
    parser.add_argument("input", nargs="?", help="Image path")
    parser.add_argument("--video", type=str, default=None, help="Video path")
    parser.add_argument("--debug", action="store_true", help="Output debug visualization")
    parser.add_argument("--no-kalman", action="store_true", help="Disable Kalman smoothing")
    args = parser.parse_args()

    detector = LaneDetector()

    if args.video:
        cap = cv2.VideoCapture(args.video)
        fps = cap.get(cv2.CAP_PROP_FPS)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out = cv2.VideoWriter("output_lane_video.mp4",
                              cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            lanes = detector.detect(frame_rgb, use_kalman=not args.no_kalman)
            if lanes:
                result = detector.draw_lane(frame_rgb, lanes)
                result = detector.draw_info(result, lanes)
            else:
                result = frame_rgb
            result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
            out.write(result_bgr)
            frame_count += 1
            if frame_count % 30 == 0:
                print(f"  Processed {frame_count} frames...")

        cap.release()
        out.release()
        print(f"Done. {frame_count} frames saved to output_lane_video.mp4")
        sys.exit(0)

    if not args.input:
        print("Usage: python lane_detector.py <image_path> [--debug]")
        print("       python lane_detector.py --video <video_path>")
        sys.exit(1)

    img = cv2.imread(args.input)
    if img is None:
        print(f"Cannot read: {args.input}")
        sys.exit(1)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    if args.debug:
        debug = detector.detect_with_debug(img)
        lanes = debug["lanes"]
    else:
        lanes = detector.detect(img)

    if lanes is None:
        print("No lanes detected!")
        sys.exit(1)

    result = detector.draw_lane(img, lanes)
    result = detector.draw_info(result, lanes)
    result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
    cv2.imwrite("output_lane_result.jpg", result_bgr)

    if args.debug:
        debug_img = detector.draw_debug(img, debug)
        debug_bgr = cv2.cvtColor(debug_img, cv2.COLOR_RGB2BGR)
        cv2.imwrite("output_lane_debug.jpg", debug_bgr)
        print("Saved output_lane_debug.jpg (diagnostic panels)")

    print(f"Left curvature: {lanes.left_curvature:.0f}m, Right: {lanes.right_curvature:.0f}m")
    print(f"Offset: {lanes.vehicle_offset:.3f}m")
    status = detector.ldw.assess(lanes.vehicle_offset,
                                  (lanes.left_curvature + lanes.right_curvature) / 2)
    print(f"LDW Status: {status}")
    print("Saved to output_lane_result.jpg")
