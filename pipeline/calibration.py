"""Perspective transform calibration: save/load to JSON."""

import json
import numpy as np
from typing import Optional, Tuple


def save_calibration(filepath: str, src: np.ndarray, dst: np.ndarray,
                     M: np.ndarray, Minv: np.ndarray):
    """Save perspective transform matrices to JSON."""
    data = {
        "src": src.tolist(),
        "dst": dst.tolist(),
        "M": M.tolist(),
        "Minv": Minv.tolist(),
    }
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)


def load_calibration(filepath: str) -> Optional[Tuple[np.ndarray, ...]]:
    """Load perspective transform matrices from JSON.

    Returns: (src, dst, M, Minv) or None if file not found.
    """
    try:
        with open(filepath, "r") as f:
            data = json.load(f)
        src = np.float32(data["src"])
        dst = np.float32(data["dst"])
        M = np.float64(data["M"])
        Minv = np.float64(data["Minv"])
        return src, dst, M, Minv
    except (FileNotFoundError, KeyError, json.JSONDecodeError):
        return None
