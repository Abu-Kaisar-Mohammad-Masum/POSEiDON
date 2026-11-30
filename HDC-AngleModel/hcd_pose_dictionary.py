# build_hdc_dictionary.py
import json
from pathlib import Path
import numpy as np

# ========= CONFIG =========
D = 4096                # dimensionality
GRID_X = 18             # number of bins along x (width, horizontal)
GRID_Y = 32             # number of bins along y (height, vertical)
SEED = 12345            # for reproducibility
OUT_JSON = Path(r"C:\Users\C00478780\Desktop\PoseClassification\HDC-Personal-DataSet\hdc_pose_dict_4096.json")
# ==========================

rng = np.random.default_rng(SEED)

def random_bipolar(d: int) -> np.ndarray:
    """Random bipolar hypervector in {-1, +1}^D with ~50/50 distribution."""
    return np.where(rng.standard_normal(d) >= 0, 1, -1).astype(int)

# MediaPipe / ML Kit 33 landmark names, in index order
JOINT_NAMES = [
    "NOSE",                 # 0
    "LEFT_EYE_INNER",       # 1
    "LEFT_EYE",             # 2
    "LEFT_EYE_OUTER",       # 3
    "RIGHT_EYE_INNER",      # 4
    "RIGHT_EYE",            # 5
    "RIGHT_EYE_OUTER",      # 6
    "LEFT_EAR",             # 7
    "RIGHT_EAR",            # 8
    "LEFT_MOUTH",           # 9
    "RIGHT_MOUTH",          # 10
    "LEFT_SHOULDER",        # 11
    "RIGHT_SHOULDER",       # 12
    "LEFT_ELBOW",           # 13
    "RIGHT_ELBOW",          # 14
    "LEFT_WRIST",           # 15
    "RIGHT_WRIST",          # 16
    "LEFT_PINKY",           # 17
    "RIGHT_PINKY",          # 18
    "LEFT_INDEX",           # 19
    "RIGHT_INDEX",          # 20
    "LEFT_THUMB",           # 21
    "RIGHT_THUMB",          # 22
    "LEFT_HIP",             # 23
    "RIGHT_HIP",            # 24
    "LEFT_KNEE",            # 25
    "RIGHT_KNEE",           # 26
    "LEFT_ANKLE",           # 27
    "RIGHT_ANKLE",          # 28
    "LEFT_HEEL",            # 29
    "RIGHT_HEEL",           # 30
    "LEFT_FOOT_INDEX",      # 31
    "RIGHT_FOOT_INDEX"      # 32
]

def build_joint_hvs():
    """Return dict: joint_name -> list[int] (length D, -1 or +1)."""
    joint_hv = {}
    for name in JOINT_NAMES:
        hv = random_bipolar(D)
        joint_hv[name] = hv.tolist()
    return joint_hv

def build_pos_x_hvs(grid_x: int):
    """
    Return dict: key 'ix' -> list[int] (length D) for X-axis positions.
    ix in [0, grid_x-1], along image width.
    """
    pos_x = {}
    for ix in range(grid_x):
        hv = random_bipolar(D)
        pos_x[str(ix)] = hv.tolist()
    return pos_x

def build_pos_y_hvs(grid_y: int):
    """
    Return dict: key 'iy' -> list[int] (length D) for Y-axis positions.
    iy in [0, grid_y-1], along image height.
    """
    pos_y = {}
    for iy in range(grid_y):
        hv = random_bipolar(D)
        pos_y[str(iy)] = hv.tolist()
    return pos_y

def main():
    joint_hv = build_joint_hvs()
    pos_x_hv = build_pos_x_hvs(GRID_X)
    pos_y_hv = build_pos_y_hvs(GRID_Y)

    out = {
        "D": D,
        "seed": SEED,
        "grid_x": GRID_X,            # number of X bins (width)
        "grid_y": GRID_Y,            # number of Y bins (height)
        "joint_names": JOINT_NAMES,  # index -> name mapping
        "joint_hv": joint_hv,        # joint_name -> [-1,+1,...]
        "pos_x_hv": pos_x_hv,        # "ix" -> [-1,+1,...]
        "pos_y_hv": pos_y_hv         # "iy" -> [-1,+1,...]
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(out, f)
    print(f"Saved HDC dictionary to: {OUT_JSON}")

if __name__ == "__main__":
    main()
