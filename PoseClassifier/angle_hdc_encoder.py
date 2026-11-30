"""
hdc_angle_encoder.py

Encoder for angle-based HDC pose representation.

Uses:
  - 8 joint symbol hypervectors (from hdc_angle_dict.py)
  - 18 angle-bin hypervectors over 0–180 degrees (10° each)

Given a set of 8 joint angles (in degrees), it produces a
single bipolar hypervector (±1, int8) representing the pose.
"""

from typing import Dict, Any
import numpy as np

from angle_hdc_dict import hdc_angle_dict


# -----------------------------
# Helpers
# -----------------------------

def angle_to_bin(theta_deg: float,
                 bin_size_deg: float,
                 num_bins: int) -> int:
    """
    Map an angle [0,180] to a bin index.
    """
    if np.isnan(theta_deg):
        return -1

    theta = max(0.0, min(180.0 - 1e-6, float(theta_deg)))
    b = int(theta // bin_size_deg)

    return max(0, min(num_bins - 1, b))


def bipolar_sign(vector: np.ndarray) -> np.ndarray:
    """Convert real vector -> bipolar ±1."""
    signs = (vector >= 0).astype(np.int8)
    signs[signs == 0] = -1
    return signs


# -----------------------------
# Encoder
# -----------------------------

JOINT_COLUMN_TO_SYMBOL = {
    "left_shoulder_angle":  "left_shoulder",
    "right_shoulder_angle": "right_shoulder",
    "left_elbow_angle":     "left_elbow",
    "right_elbow_angle":    "right_elbow",
    "left_hip_angle":       "left_hip",
    "right_hip_angle":      "right_hip",
    "left_knee_angle":      "left_knee",
    "right_knee_angle":     "right_knee",
}


def encode_pose_angles(
    joint_angles: Dict[str, float],
    hdc_dict: Dict[str, Any] = hdc_angle_dict,
) -> np.ndarray:

    dimension = hdc_dict["dimension"]
    symbols = hdc_dict["symbols"]
    angle_bins = hdc_dict["angle_bins"]
    bin_size = hdc_dict["angle_bin_size_deg"]
    num_bins = len(angle_bins)

    acc = np.zeros(dimension, dtype=np.int32)
    valid = False

    for col, sym in JOINT_COLUMN_TO_SYMBOL.items():
        if col not in joint_angles:
            continue
        a = joint_angles[col]
        if a is None or np.isnan(a):
            continue

        b = angle_to_bin(a, bin_size, num_bins)
        if b < 0: continue

        S = symbols[sym]
        L = angle_bins[b]

        Hjoint = (S.astype(np.int16) * L.astype(np.int16)).astype(np.int32)
        acc += Hjoint
        valid = True

    if not valid:
        return np.zeros(dimension, dtype=np.int8)

    return bipolar_sign(acc)


def encode_pose_from_row(row, hdc_dict=hdc_angle_dict):
    """Encode directly from a Pandas row."""
    joint_angles = {}
    for col in JOINT_COLUMN_TO_SYMBOL:
        if col in row:
            joint_angles[col] = float(row[col])
    return encode_pose_angles(joint_angles, hdc_dict)
