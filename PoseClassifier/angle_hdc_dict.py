
"""
hdc_angle_dict.py

Generates HDC hypervectors for:
  - 8 joint symbols (shoulder, elbow, hip, knee on left/right)
  - 18 angle bins for 0–180 degrees (10 degrees per bin)

Dimensionality: D = 4096 (±1 bipolar vectors).

You can import `hdc_angle_dict` from this file, or call
`generate_hdc_angle_dict()` to regenerate with different seeds/params.
"""

import numpy as np

# -----------------------------
# Configuration
# -----------------------------
DIMENSION = 8000
NUM_ANGLE_BINS = 18      # 0–180 degrees => 10° per bin
SEED = 42                # fix for reproducibility

# Names for the 8 joint angle symbols
JOINT_SYMBOL_NAMES = [
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
]

def _random_bipolar_vector(dimension: int, rng: np.random.Generator) -> np.ndarray:
    """
    Generate a bipolar hypervector of shape (dimension,)
    with values in {-1, +1}, approximately 50/50.
    """
    hv = rng.choice([-1, 1], size=dimension)
    return hv.astype(np.int8)

def _create_symbol_vectors(dimension: int, rng: np.random.Generator) -> dict:
    """Create random symbol hypervectors for each joint angle."""
    symbols = {}
    for name in JOINT_SYMBOL_NAMES:
        symbols[name] = _random_bipolar_vector(dimension, rng)
    return symbols

def _create_angle_bin_vectors(dimension: int,
                              num_bins: int,
                              rng: np.random.Generator) -> dict:
    """
    Create random hypervectors for angle bins.

    Bins over 0–180 degrees:
      bin 0: [  0,  10)
      bin 1: [ 10,  20)
      ...
      bin 17: [170, 180]
    """
    angle_bins = {}
    for b in range(num_bins):
        angle_bins[b] = _random_bipolar_vector(dimension, rng)
    return angle_bins

def generate_hdc_angle_dict(
    dimension: int = DIMENSION,
    num_angle_bins: int = NUM_ANGLE_BINS,
    seed: int = SEED,
) -> dict:
    rng = np.random.default_rng(seed)

    symbols = _create_symbol_vectors(dimension, rng)
    angle_bins = _create_angle_bin_vectors(dimension, num_angle_bins, rng)

    angle_bin_size = 180.0 / num_angle_bins  # => 10 degrees here

    return {
        "dimension": dimension,
        "symbols": symbols,
        "angle_bins": angle_bins,
        "angle_bin_size_deg": angle_bin_size,
    }

# Default generated version
hdc_angle_dict = generate_hdc_angle_dict()


# -----------------------------
# Optional helpers
# -----------------------------

def save_hdc_angle_dict_npz(hdc_dict: dict, path: str):
    """Save symbol and angle vectors to .npz file."""
    npz_data = {
        "dimension": np.array([hdc_dict["dimension"]], dtype=np.int32),
        "angle_bin_size_deg": np.array([hdc_dict["angle_bin_size_deg"]],
                                       dtype=np.float32),
    }

    for name, hv in hdc_dict["symbols"].items():
        key = f"symbol_{name}"
        npz_data[key] = hv

    for b, hv in hdc_dict["angle_bins"].items():
        key = f"angle_bin_{b}"
        npz_data[key] = hv

    np.savez(path, **npz_data)


def hdc_angle_dict_to_json_friendly(hdc_dict: dict) -> dict:
    """Convert hypervectors to pure Python lists for JSON export."""
    json_dict = {
        "dimension": hdc_dict["dimension"],
        "angle_bin_size_deg": float(hdc_dict["angle_bin_size_deg"]),
        "symbols": {},
        "angle_bins": {},
    }

    for name, hv in hdc_dict["symbols"].items():
        json_dict["symbols"][name] = hv.tolist()

    for b, hv in hdc_dict["angle_bins"].items():
        json_dict["angle_bins"][str(b)] = hv.tolist()

    return json_dict
