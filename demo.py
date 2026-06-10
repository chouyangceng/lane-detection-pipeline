"""Demo: generate synthetic highway and run full lane detection pipeline.

Usage:
    python demo.py                  # basic detection
    python demo.py --debug          # full diagnostic visualization
    python demo.py --save           # save all outputs
    python demo.py --multi-frame    # simulate multi-frame with Kalman smoothing
"""

import cv2
import numpy as np
import sys
import os
import argparse

sys.path.insert(0, os.path.dirname(__file__))
from lane_detector import LaneDetector


def generate_synthetic_highway():
    """Create a synthetic highway scene with curved lane lines."""
    h, w = 720, 1280
    img = np.zeros((h, w, 3), dtype=np.uint8)

    # Sky gradient
    for y in range(h // 2):
        color = int(135 - y * 0.08)
        img[y, :] = [color, color + 20, 200 - y * 0.1]

    # Road surface
    img[h // 2:, :] = [80, 80, 80]

    # Lane lines (white, curved)
    mid_x = w // 2
    for y in range(h // 2, h):
        t = (y - h / 2) / (h / 2)
        curve = 80 * (t ** 2)
        left_x = int(mid_x - 370 + curve)
        right_x = int(mid_x + 370 - curve * 0.5)
        # Dashed left line
        if (y // 40) % 2 == 0:
            cv2.line(img, (left_x - 3, y), (left_x + 3, y), (255, 255, 255), 2)
        # Solid right line
        cv2.line(img, (right_x - 2, y), (right_x + 2, y), (255, 255, 255), 2)

    # Central dashed line
    for y in range(h // 2, h):
        if (y // 30) % 2 == 0:
            cv2.line(img, (mid_x - 1, y), (mid_x + 1, y), (200, 200, 200), 1)

    # Road texture noise
    noise = np.random.randint(0, 15, (h, w), dtype=np.uint8)
    img[h // 2:, :, 0] = np.clip(img[h // 2:, :, 0] + noise[h // 2:, :], 0, 255)

    return img.astype(np.uint8)


def generate_perturbed_highway(base_img, t):
    """Generate a slightly perturbed version for multi-frame Kalman test."""
    h, w = base_img.shape[:2]
    img = base_img.copy()
    # Slight lateral shift + noise to simulate vehicle motion
    shift = int(3 * np.sin(0.1 * t))
    M = np.float32([[1, 0, shift], [0, 1, 0]])
    img = cv2.warpAffine(img, M, (w, h))
    noise = np.random.randint(0, 20, (h, w), dtype=np.uint8)
    img[h // 2:, :, 0] = np.clip(img[h // 2:, :, 0] + noise[h // 2:, :], 0, 255)
    return img


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lane Detection Pipeline Demo")
    parser.add_argument("--debug", action="store_true", help="Full debug visualization")
    parser.add_argument("--save", action="store_true", help="Save outputs (no display)")
    parser.add_argument("--multi-frame", action="store_true",
                        help="Multi-frame Kalman smoothing test")
    args = parser.parse_args()

    if args.save:
        import matplotlib
        matplotlib.use("Agg")

    print("Generating synthetic highway scene...")
    base_img = generate_synthetic_highway()
    cv2.imwrite("test_highway.jpg", base_img)

    detector = LaneDetector()

    if args.multi_frame:
        print("\nMulti-frame Kalman smoothing test (10 frames)...")
        print(f"  {'Frame':<8} {'Left Curv':>12} {'Right Curv':>12} {'Offset':>10}  LDW")
        print(f"  {'-'*62}")

        for frame in range(10):
            img = generate_perturbed_highway(base_img, frame)
            lanes = detector.detect(img, use_kalman=True)

            if lanes:
                cur = (lanes.left_curvature + lanes.right_curvature) / 2
                status = detector.ldw.assess(lanes.vehicle_offset, cur)
                print(f"  {frame:<8} {lanes.left_curvature:>11.0f}m {lanes.right_curvature:>11.0f}m "
                      f"{lanes.vehicle_offset:>9.3f}m  {status}")

                if frame == 9:  # last frame
                    result = detector.draw_lane(img, lanes)
                    result = detector.draw_info(result, lanes)
                    cv2.imwrite("output_lane_result.jpg",
                               cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
            else:
                print(f"  {frame:<8} {'FAIL':>12} {'FAIL':>12} {'—':>10}")

        print(f"\nKalman smoothing enabled — filter converges over frames.")
        print("Saved output_lane_result.jpg (final frame)")

    elif args.debug:
        print("Running full diagnostic pipeline...")
        debug = detector.detect_with_debug(base_img)
        lanes = debug["lanes"]

        if lanes is None:
            print("ERROR: No lanes detected!")
            sys.exit(1)

        result = detector.draw_lane(base_img, lanes)
        result = detector.draw_info(result, lanes)
        cv2.imwrite("output_lane_result.jpg",
                    cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
        debug_img = detector.draw_debug(base_img, debug)
        cv2.imwrite("output_lane_debug.jpg",
                    cv2.cvtColor(debug_img, cv2.COLOR_RGB2BGR))

        print(f"  Left curvature:   {lanes.left_curvature:.0f} m")
        print(f"  Right curvature:  {lanes.right_curvature:.0f} m")
        print(f"  Vehicle offset:   {lanes.vehicle_offset:.3f} m")
        status = detector.ldw.assess(lanes.vehicle_offset,
                                      (lanes.left_curvature + lanes.right_curvature) / 2)
        print(f"  LDW Status:       {status}")
        print("Saved: output_lane_result.jpg + output_lane_debug.jpg (6-panel diagnostic)")

    else:
        print("Running lane detection...")
        lanes = detector.detect(base_img)

        if lanes is None:
            print("ERROR: No lanes detected!")
            sys.exit(1)

        result = detector.draw_lane(base_img, lanes)
        result = detector.draw_info(result, lanes)
        cv2.imwrite("output_lane_result.jpg",
                    cv2.cvtColor(result, cv2.COLOR_RGB2BGR))

        print(f"  Left curvature:   {lanes.left_curvature:.0f} m")
        print(f"  Right curvature:  {lanes.right_curvature:.0f} m")
        print(f"  Vehicle offset:   {lanes.vehicle_offset:.3f} m")
        status = detector.ldw.assess(lanes.vehicle_offset,
                                      (lanes.left_curvature + lanes.right_curvature) / 2)
        print(f"  LDW Status:       {status}")
        print("Saved: test_highway.jpg (input) & output_lane_result.jpg (annotated)")
