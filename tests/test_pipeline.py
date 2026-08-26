"""Unit tests for lane detection pipeline."""

import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from pipeline import Preprocessor, SlidingWindowDetector, KalmanLaneTracker, LaneDepartureWarning
from lane_detector import LaneDetector
from pipeline.detect import LaneLines
from demo import generate_synthetic_highway


class TestPreprocessor:
    def setup_method(self):
        self.img = generate_synthetic_highway()
        self.pre = Preprocessor()

    def test_threshold_returns_binary(self):
        binary = self.pre.threshold(self.img)
        assert binary.dtype == np.uint8 or binary.max() <= 1
        assert binary.shape[:2] == self.img.shape[:2]
        assert np.any(binary > 0)

    def test_threshold_debug_returns_all_keys(self):
        debug = self.pre.threshold_debug(self.img)
        for key in ["s_channel", "b_channel", "sobel_x", "grad_mag", "combined"]:
            assert key in debug
            assert debug[key].shape[:2] == self.img.shape[:2]

    def test_perspective_transform(self):
        binary = self.pre.threshold(self.img)
        self.pre.compute_perspective(self.img.shape)
        warped = self.pre.warp(binary)
        assert warped.shape == binary.shape
        assert self.pre.M is not None
        assert self.pre.Minv is not None

    def test_unwarp(self):
        binary = self.pre.threshold(self.img)
        self.pre.compute_perspective(self.img.shape)
        warped = self.pre.warp(binary)
        overlay = np.dstack([warped * 100, warped * 100, warped * 100]).astype(np.uint8)
        unwarped = self.pre.unwarp(overlay, self.img.shape)
        assert unwarped.shape == self.img.shape


class TestDetector:
    def setup_method(self):
        self.img = generate_synthetic_highway()
        self.pre = Preprocessor()
        self.det = SlidingWindowDetector()

    def _get_warped(self):
        binary = self.pre.threshold(self.img)
        self.pre.compute_perspective(self.img.shape)
        return self.pre.warp(binary)

    def test_detects_lanes(self):
        lanes = self.det.detect(self._get_warped())
        assert lanes is not None
        assert isinstance(lanes, LaneLines)
        assert lanes.left_fit is not None
        assert lanes.right_fit is not None
        assert len(lanes.left_fit) == 3

    def test_curvature_positive(self):
        lanes = self.det.detect(self._get_warped())
        assert lanes.left_curvature > 0
        assert lanes.right_curvature > 0

    def test_offset_within_range(self):
        lanes = self.det.detect(self._get_warped())
        assert abs(lanes.vehicle_offset) < 5.0

    def test_empty_input(self):
        empty = np.zeros((720, 1280), dtype=np.uint8)
        lanes = self.det.detect(empty)
        assert lanes is None


class TestLaneDetectorTracking:
    def test_kalman_smoothed_coefficients_refresh_derived_metrics(self, monkeypatch):
        detector = LaneDetector()

        def shifted_update(left_fit, right_fit):
            return left_fit + np.array([0.0, 0.0, 8.0]), right_fit + np.array([0.0, 0.0, 8.0])

        monkeypatch.setattr(detector.kalman, "update", shifted_update)
        lanes = detector.detect(generate_synthetic_highway(), use_kalman=True)

        assert lanes is not None
        assert np.allclose(lanes.left_fitx, np.polyval(lanes.left_fit, lanes.ploty))
        assert np.allclose(lanes.right_fitx, np.polyval(lanes.right_fit, lanes.ploty))

    def test_quality_gate_accepts_synthetic_highway(self):
        detector = LaneDetector()
        assert detector.detect(generate_synthetic_highway()) is not None
        assert detector.last_quality.valid
        assert 0.0 <= detector.last_quality.confidence <= 1.0

    def test_short_detection_dropout_uses_bounded_marked_prediction(self, monkeypatch):
        detector = LaneDetector(max_missed_frames=2, fallback_decay=0.5)
        measured = detector.detect(generate_synthetic_highway())
        measured_confidence = detector.last_quality.confidence
        assert measured is not None

        monkeypatch.setattr(detector.detector, "detect", lambda warped: None)
        first_prediction = detector.detect(generate_synthetic_highway())
        assert first_prediction is not None
        assert detector.last_quality.source == "prediction"
        assert detector.last_quality.stale_frames == 1
        assert detector.last_quality.confidence == measured_confidence * 0.5
        assert first_prediction.left_x is None and first_prediction.right_x is None

        second_prediction = detector.detect(generate_synthetic_highway())
        assert second_prediction is not None
        assert detector.last_quality.stale_frames == 2
        assert detector.detect(generate_synthetic_highway()) is None
        assert detector.last_quality.reason == "temporal fallback expired"

    def test_invalid_geometry_does_not_contaminate_temporal_state(self, monkeypatch):
        detector = LaneDetector(max_missed_frames=1)
        measured = detector.detect(generate_synthetic_highway())
        original_left = measured.left_fit.copy()
        invalid = LaneLines(
            left_fit=np.array([0.0, 0.0, 800.0]),
            right_fit=np.array([0.0, 0.0, 300.0]),
            left_fitx=np.full(720, 800.0),
            right_fitx=np.full(720, 300.0),
            ploty=np.linspace(0, 719, 720),
            left_curvature=1e6,
            right_curvature=1e6,
            vehicle_offset=0.0,
        )
        monkeypatch.setattr(detector.detector, "detect", lambda warped: invalid)

        fallback = detector.detect(generate_synthetic_highway())
        assert fallback is not None
        assert np.allclose(fallback.left_fit, original_left)
        assert "lane lines cross" in detector.last_quality.reason

    def test_fallback_is_not_available_if_kalman_was_disabled(self, monkeypatch):
        detector = LaneDetector(max_missed_frames=2)
        assert detector.detect(generate_synthetic_highway(), use_kalman=False) is not None
        monkeypatch.setattr(detector.detector, "detect", lambda warped: None)
        assert detector.detect(generate_synthetic_highway(), use_kalman=True) is None


class TestLaneQualityGate:
    def test_rejects_crossing_and_narrow_lanes(self):
        from pipeline import LaneQualityGate

        gate = LaneQualityGate()
        y = np.linspace(0, 719, 720)
        crossing = gate.assess(np.array([0, 0, 700]), np.array([0, 0, 300]), y, 3.7 / 700)
        narrow = gate.assess(np.array([0, 0, 300]), np.array([0, 0, 500]), y, 3.7 / 700)
        assert not crossing.valid and crossing.reason == "lane lines cross"
        assert not narrow.valid and narrow.reason == "lane width out of range"


class TestKalman:
    def test_initialization(self):
        kf = KalmanLaneTracker()
        left = np.array([0.0, 0.0, 300.0])
        right = np.array([0.0, 0.0, 900.0])
        ls, rs = kf.update(left, right)
        assert np.allclose(ls, left)
        assert np.allclose(rs, right)

    def test_smoothing_reduces_jitter(self):
        kf = KalmanLaneTracker(process_noise=0.001, measurement_noise=0.5)
        left_base = np.array([0.0, 0.0, 300.0])
        right_base = np.array([0.0, 0.0, 900.0])
        kf.update(left_base, right_base)  # init

        noisy_left = np.array([0.0, 0.0, 310.0])
        noisy_right = np.array([0.0, 0.0, 890.0])
        ls, rs = kf.update(noisy_left, noisy_right)
        # Smoothed should be between base and noisy
        assert 300 < ls[2] < 310
        assert 890 < rs[2] < 900

    def test_convergence(self):
        kf = KalmanLaneTracker(process_noise=0.001, measurement_noise=0.5)
        left_base = np.array([0.0, 0.0, 300.0])
        right_base = np.array([0.0, 0.0, 900.0])
        kf.update(left_base, right_base)
        for _ in range(20):
            ls, rs = kf.update(left_base + np.random.normal(0, 5, 3),
                              right_base + np.random.normal(0, 5, 3))
        assert abs(ls[2] - 300) < 10
        assert abs(rs[2] - 900) < 10

    def test_reset(self):
        kf = KalmanLaneTracker()
        kf.update(np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0]))
        kf.reset()
        assert not kf._initialized

    def test_prediction_keeps_random_walk_mean_and_increases_uncertainty(self):
        kf = KalmanLaneTracker(process_noise=0.1)
        left = np.array([0.0, 0.0, 300.0])
        right = np.array([0.0, 0.0, 900.0])
        kf.update(left, right)
        before = kf.lateral_uncertainty()
        predicted_left, predicted_right = kf.predict()
        assert np.allclose(predicted_left, left)
        assert np.allclose(predicted_right, right)
        assert kf.lateral_uncertainty() > before

    def test_normalized_state_preserves_pixel_polynomial(self):
        kf = KalmanLaneTracker()
        left = np.array([2.0e-4, -0.15, 310.0])
        right = np.array([2.2e-4, -0.12, 1010.0])
        smoothed_left, smoothed_right = kf.update(left, right)
        assert np.allclose(smoothed_left, left)
        assert np.allclose(smoothed_right, right)
        assert 1.0 < kf.lateral_uncertainty() < 3.0

    def test_rejects_invalid_uncertainty_row(self):
        kf = KalmanLaneTracker()
        kf.update(np.array([0.0, 0.0, 300.0]), np.array([0.0, 0.0, 900.0]))
        import pytest
        with pytest.raises(ValueError):
            kf.lateral_uncertainty(1.1)


class TestLDW:
    def setup_method(self):
        self.ldw = LaneDepartureWarning()

    def test_safe(self):
        assert self.ldw.assess(0.1, 1000) == "SAFE"
        assert self.ldw.assess(-0.3, 5000) == "SAFE"

    def test_warn_left(self):
        assert self.ldw.assess(-0.8, 500) == "WARN_LEFT"

    def test_warn_right(self):
        assert self.ldw.assess(0.9, 500) == "WARN_RIGHT"

    def test_danger(self):
        assert "DANGER" in self.ldw.assess(1.5, 100)
        assert "DANGER" in self.ldw.assess(-1.5, 100)

    def test_color_for_status(self):
        assert self.ldw.color_for_status("SAFE") == (0, 255, 0)
        assert self.ldw.color_for_status("DANGER_LEFT") == (0, 0, 255)


class TestLaneClassifier:
    def test_solid_line(self):
        from pipeline.lane_classifier import LaneClassifier
        lc = LaneClassifier(n_segments=10, fill_ratio_threshold=0.5)
        # Dense pixels: all segments filled
        y = np.linspace(0, 719, 200)
        x = 300 + np.random.normal(0, 2, 200)
        typ, ratio, segs = lc.classify(x, y, 720)
        assert typ == "solid"
        assert ratio >= 0.5

    def test_dashed_line(self):
        from pipeline.lane_classifier import LaneClassifier
        lc = LaneClassifier(n_segments=10, fill_ratio_threshold=0.5)
        # Pixels only in 3 out of 10 segments (ratio=0.3)
        seg_h = 72
        y = np.concatenate([
            np.linspace(0 * seg_h, 1 * seg_h - 1, 30),
            np.linspace(4 * seg_h, 5 * seg_h - 1, 30),
            np.linspace(8 * seg_h, 9 * seg_h - 1, 30),
        ])
        x = 300 + np.random.normal(0, 2, len(y))
        typ, ratio, segs = lc.classify(x, y, 720)
        assert typ in ("dashed", "unknown")
        assert ratio < 0.5

    def test_unknown_empty(self):
        from pipeline.lane_classifier import LaneClassifier
        lc = LaneClassifier()
        typ, ratio, segs = lc.classify(np.array([]), np.array([]), 720)
        assert typ == "unknown"

    def test_classify_both(self):
        from pipeline.lane_classifier import LaneClassifier
        lc = LaneClassifier(n_segments=10)
        y = np.linspace(0, 719, 200)
        x = 300 + np.random.normal(0, 2, 200)
        result = lc.classify_both(x, y, x + 300, y, 720)
        assert "left" in result and "right" in result
        assert result["left"]["type"] == "solid"


class TestCalibration:
    def test_save_load_roundtrip(self):
        from pipeline.calibration import save_calibration, load_calibration
        import tempfile, os
        src = np.float32([[0, 0], [100, 0], [100, 100], [0, 100]])
        dst = np.float32([[10, 10], [90, 10], [90, 90], [10, 90]])
        M = np.eye(3)
        Minv = np.eye(3)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            tmp = f.name
        try:
            save_calibration(tmp, src, dst, M, Minv)
            result = load_calibration(tmp)
            assert result is not None
            s, d, m, mi = result
            assert np.allclose(s, src)
            assert np.allclose(m, M)
        finally:
            os.unlink(tmp)

    def test_load_nonexistent(self):
        from pipeline.calibration import load_calibration
        assert load_calibration("/nonexistent/path.json") is None


class TestPipelineIntegration:
    def test_full_pipeline(self):
        from lane_detector import LaneDetector
        detector = LaneDetector()
        img = generate_synthetic_highway()
        lanes = detector.detect(img)
        assert lanes is not None
        result = detector.draw_lane(img, lanes)
        result = detector.draw_info(result, lanes)
        assert result.shape == img.shape

    def test_debug_mode(self):
        from lane_detector import LaneDetector
        detector = LaneDetector()
        img = generate_synthetic_highway()
        debug = detector.detect_with_debug(img)
        assert "thresholds" in debug
        assert "warped" in debug
        assert "lanes" in debug

    def test_debug_visualization(self):
        from lane_detector import LaneDetector
        detector = LaneDetector()
        img = generate_synthetic_highway()
        debug = detector.detect_with_debug(img)
        debug_img = detector.draw_debug(img, debug)
        assert debug_img.shape[:2] == img.shape[:2]


def test_uncertainty_benchmark_writes_reproducible_artifacts(tmp_path):
    from experiments.uncertainty_benchmark import run

    metrics = run(tmp_path, frames=110, seed=11)
    assert 0.85 <= metrics["coverage_95"] <= 1.0
    assert metrics["peak_dropout_sigma_px"] > metrics["mean_sigma_px"]
    assert (tmp_path / "uncertainty_trace.csv").is_file()
    assert (tmp_path / "uncertainty_benchmark.png").is_file()
