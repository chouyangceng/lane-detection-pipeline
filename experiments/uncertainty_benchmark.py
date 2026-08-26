"""Deterministic covariance benchmark for the normalized lane tracker."""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Union

import cv2
import numpy as np

from pipeline.postprocess import KalmanLaneTracker


def run(output_dir: Union[str, Path], frames: int = 140, seed: int = 7) -> Dict[str, float]:
    if frames < 40:
        raise ValueError("benchmark requires at least 40 frames")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    tracker = KalmanLaneTracker()
    scale = np.array([tracker.y_scale**2, tracker.y_scale, 1.0])
    projection = np.ones(3)
    truth_left = np.array([70.0, -85.0, 315.0])
    truth_right = np.array([70.0, -85.0, 1015.0])
    records = []

    for frame in range(frames):
        if frame:
            truth_left += rng.normal(0.0, np.sqrt(tracker.q), 3)
            truth_right += rng.normal(0.0, np.sqrt(tracker.q), 3)
        dropout = (50 <= frame < 60) or (90 <= frame < 105)
        if dropout and tracker.initialized:
            left_fit, right_fit = tracker.predict()
        else:
            measured_left = truth_left + rng.normal(0.0, np.sqrt(tracker.r), 3)
            measured_right = truth_right + rng.normal(0.0, np.sqrt(tracker.r), 3)
            left_fit, right_fit = tracker.update(measured_left / scale, measured_right / scale)
        estimate_left = left_fit * scale
        estimate_right = right_fit * scale
        sigma = tracker.lateral_uncertainty()
        left_error = float(projection @ (estimate_left - truth_left))
        right_error = float(projection @ (estimate_right - truth_right))
        records.append((frame, int(dropout), left_error, right_error, sigma))

    trace_path = output / "uncertainty_trace.csv"
    with trace_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("frame", "dropout", "left_error_px", "right_error_px", "sigma_px"))
        writer.writerows(records)

    data = np.asarray(records, dtype=float)
    evaluation = data[20:]
    errors = np.abs(evaluation[:, 2:4])
    sigma = evaluation[:, 4, None]
    metrics = {
        "frames": float(frames),
        "seed": float(seed),
        "coverage_95": float(np.mean(errors <= 1.96 * sigma)),
        "rmse_px": float(np.sqrt(np.mean(evaluation[:, 2:4] ** 2))),
        "mean_sigma_px": float(np.mean(evaluation[:, 4])),
        "peak_dropout_sigma_px": float(np.max(evaluation[evaluation[:, 1] > 0, 4])),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _draw_chart(data, output / "uncertainty_benchmark.png")
    return metrics


def _draw_chart(data: np.ndarray, path: Path) -> None:
    canvas = np.full((760, 1280, 3), 248, dtype=np.uint8)
    left, right = 90, 1230
    top_panel = (90, 355)
    bottom_panel = (440, 705)
    cv2.putText(canvas, "Normalized Kalman lane tracker: uncertainty benchmark", (90, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (35, 35, 35), 2, cv2.LINE_AA)

    def x_at(frame):
        return int(left + frame * (right - left) / max(len(data) - 1, 1))

    for start, end in ((50, 60), (90, 105)):
        cv2.rectangle(canvas, (x_at(start), top_panel[0]), (x_at(end), bottom_panel[1]),
                      (235, 225, 210), -1)
    error_limit = max(3.0, float(np.max(np.abs(data[:, 2:4]))) * 1.15,
                      float(np.max(1.96 * data[:, 4])) * 1.15)

    def y_error(value):
        top, bottom = top_panel
        return int((top + bottom) / 2 - value * (bottom - top) / (2 * error_limit))

    band_upper = np.array([(x_at(row[0]), y_error(1.96 * row[4])) for row in data], np.int32)
    band_lower = np.array([(x_at(row[0]), y_error(-1.96 * row[4])) for row in data], np.int32)
    cv2.fillPoly(canvas, [np.vstack((band_upper, band_lower[::-1]))], (224, 238, 248))
    for column, color in ((2, (204, 92, 41)), (3, (62, 126, 188))):
        points = np.array([(x_at(row[0]), y_error(row[column])) for row in data], np.int32)
        cv2.polylines(canvas, [points], False, color, 2, cv2.LINE_AA)
    cv2.line(canvas, (left, y_error(0)), (right, y_error(0)), (150, 150, 150), 1)
    cv2.putText(canvas, "bottom-row error and 95% interval [px]", (left, 82),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (45, 45, 45), 2, cv2.LINE_AA)

    sigma_limit = max(float(np.max(data[:, 4])) * 1.15, 1.0)

    def y_sigma(value):
        top, bottom = bottom_panel
        return int(bottom - value * (bottom - top) / sigma_limit)

    sigma_points = np.array([(x_at(row[0]), y_sigma(row[4])) for row in data], np.int32)
    cv2.polylines(canvas, [sigma_points], False, (35, 139, 111), 3, cv2.LINE_AA)
    cv2.putText(canvas, "one-sigma lateral uncertainty [px]", (left, 432),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (45, 45, 45), 2, cv2.LINE_AA)
    cv2.putText(canvas, "shaded = missing measurement", (910, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (90, 80, 70), 1, cv2.LINE_AA)
    cv2.putText(canvas, "frame", (605, 744), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (45, 45, 45), 2, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"failed to write {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/uncertainty-benchmark")
    parser.add_argument("--frames", type=int, default=140)
    parser.add_argument("--seed", type=int, default=7)
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.output, arguments.frames, arguments.seed), indent=2))
