# hdc_class_encoder.py
import json
import numpy as np

# ---------------------------------------------------
# Hyperparameters for missing-joint handling
# ---------------------------------------------------
VIS_THR = 0.5            # visibility threshold (MediaPipe visibility in [0,1])
MISSING_WEIGHT = 0.30    # how much missing joints contribute
rng = np.random.default_rng(999)

# missing-joint position HV (created lazily to match D)
MISSING_POS_HV = None


def _get_missing_pos_hv(D):
    """
    Ensure we have a missing-position HV of length D.
    Generated once (per D) using rng.
    """
    global MISSING_POS_HV
    if MISSING_POS_HV is None or MISSING_POS_HV.shape[0] != D:
        MISSING_POS_HV = np.where(rng.standard_normal(D) >= 0, 1, -1).astype(int)
    return MISSING_POS_HV


# ---------------------------------------------------
# Utility: bipolar sign
# ---------------------------------------------------
def bipolar_sign(x):
    """Convert float vector to bipolar {-1,+1}."""
    return np.where(x >= 0, 1, -1).astype(int)


# ---------------------------------------------------
# Load dictionary JSON created earlier
# ---------------------------------------------------
def load_dictionary(path):
    """
    Load the joint HVs, X-pos HVs, Y-pos HVs from JSON.
    Returns a python dict with NumPy arrays.
    """
    with open(path, "r") as f:
        data = json.load(f)

    D = data["D"]
    joint_names = data["joint_names"]

    joint_hv = {name: np.array(hv, dtype=int)
                for name, hv in data["joint_hv"].items()}

    pos_x_hv = {int(ix): np.array(hv, dtype=int)
                for ix, hv in data["pos_x_hv"].items()}

    pos_y_hv = {int(iy): np.array(hv, dtype=int)
                for iy, hv in data["pos_y_hv"].items()}

    return {
        "D": D,
        "joint_names": joint_names,
        "joint_hv": joint_hv,
        "pos_x_hv": pos_x_hv,
        "pos_y_hv": pos_y_hv,
        "grid_x": data["grid_x"],
        "grid_y": data["grid_y"]
    }


# ---------------------------------------------------
# Encode a single joint (expects normalized coords)
# ---------------------------------------------------
def encode_joint(joint_name, x_norm, y_norm, dict_data):
    """
    Encode one joint's position using factorized binding:
            joint_pos_hv = joint_hv[j] * (X[ix] * Y[iy])
    Return: (D,) bipolar HV
    """
    GRID_X = dict_data["grid_x"]
    GRID_Y = dict_data["grid_y"]

    # clamp coords
    x_norm = float(max(0.0, min(1.0, x_norm)))
    y_norm = float(max(0.0, min(1.0, y_norm)))

    # map to discrete bins
    ix = int(round(x_norm * (GRID_X - 1)))
    iy = int(round(y_norm * (GRID_Y - 1)))

    ix = max(0, min(GRID_X - 1, ix))
    iy = max(0, min(GRID_Y - 1, iy))

    # position vectors
    X = dict_data["pos_x_hv"][ix]
    Y = dict_data["pos_y_hv"][iy]
    pos_hv = X * Y

    # joint identity
    J = dict_data["joint_hv"][joint_name]

    return J * pos_hv


# ---------------------------------------------------
# BBox helpers on array-based joint data
# ---------------------------------------------------
def compute_body_bbox_array(joint_array, vis_thr=VIS_THR, margin=0.1):
    """
    joint_array: (33,4) with [x, y, z, visibility] in full-frame normalized coords.
    Returns: (xmin, ymin, xmax, ymax) in [0,1], or None if no reliable joints.
    """
    xs = []
    ys = []
    for j in range(joint_array.shape[0]):
        x, y, z, v = joint_array[j]
        x = float(x)
        y = float(y)
        v = float(v)
        if not np.isfinite(x) or not np.isfinite(y):
            continue
        if v < vis_thr:
            continue
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            continue
        xs.append(x)
        ys.append(y)

    if not xs or not ys:
        return None

    xmin = min(xs)
    xmax = max(xs)
    ymin = min(ys)
    ymax = max(ys)

    # add margin
    w = xmax - xmin
    h = ymax - ymin
    xmin = max(0.0, xmin - margin * w)
    xmax = min(1.0, xmax + margin * w)
    ymin = max(0.0, ymin - margin * h)
    ymax = min(1.0, ymax + margin * h)

    return xmin, ymin, xmax, ymax


def normalize_array_to_bbox(joint_array, bbox):
    """
    joint_array: (33,4) [x,y,z,vis] in full-frame normalized coords.
    bbox: (xmin, ymin, xmax, ymax) in [0,1].

    Returns: new (33,4) array where x,y are in [0,1] inside the bbox.
    """
    xmin, ymin, xmax, ymax = bbox
    bw = max(1e-6, xmax - xmin)
    bh = max(1e-6, ymax - ymin)

    out = np.zeros_like(joint_array, dtype=np.float32)
    for j in range(joint_array.shape[0]):
        x, y, z, v = joint_array[j]
        x_rel = (float(x) - xmin) / bw
        y_rel = (float(y) - ymin) / bh
        out[j, 0] = x_rel
        out[j, 1] = y_rel
        out[j, 2] = float(z)
        out[j, 3] = float(v)
    return out


# ---------------------------------------------------
# Encode a full pose from (33,4) array with bbox-normalization
# ---------------------------------------------------
def encode_pose_from_array(joint_array, dict_data, use_bbox=True):
    """
    joint_array: np.ndarray shape (33,4) with [x,y,z,visibility],
                 where x,y are normalized in the full frame.
    dict_data: from load_dictionary(...)

    If use_bbox=True, we:
      - compute a body bbox from visible joints
      - re-normalize x,y inside that bbox to [0,1]
    then encode using factorized joint+position HVs with missing-joint handling.

    Returns a bipolar pose HV (D,).
    """
    D = dict_data["D"]
    joint_names = dict_data["joint_names"]
    joint_hv = dict_data["joint_hv"]

    # make a copy so we don't mutate caller's array
    arr = np.array(joint_array, dtype=np.float32)

    # compute & apply bbox normalization
    if use_bbox:
        bbox = compute_body_bbox_array(arr, vis_thr=VIS_THR)
        if bbox is not None:
            arr = normalize_array_to_bbox(arr, bbox)
        # if bbox is None, we fall back to original arr (full-frame coords)

    acc = np.zeros(D, dtype=float)
    missing_pos_hv = _get_missing_pos_hv(D)

    for idx, name in enumerate(joint_names):
        x_norm, y_norm, z, vis = arr[idx]
        x_norm = float(x_norm)
        y_norm = float(y_norm)
        vis = float(vis)

        # detect missing joint:
        missing = (
            vis < VIS_THR or
            not np.isfinite(x_norm) or not np.isfinite(y_norm) or
            x_norm < 0.0 or x_norm > 1.0 or
            y_norm < 0.0 or y_norm > 1.0
        )

        J = joint_hv[name]

        if missing:
            acc += MISSING_WEIGHT * (J * missing_pos_hv)
            continue

        # normal joint encoding (bbox-relative coords already)
        joint_pos_hv = encode_joint(name, x_norm, y_norm, dict_data)
        acc += joint_pos_hv

    return bipolar_sign(acc)


# ---------------------------------------------------
# Encode a full pose given MediaPipe-style landmarks
# ---------------------------------------------------
def encode_pose(landmarks, width, height, dict_data):
    """
    landmarks: list of 33 MediaPipe-style objects with .x, .y, .z, .visibility
               (x,y in [0,1] full-frame coords)
    width, height: unused (kept for API compatibility)
    dict_data: from load_dictionary(...)

    Returns bipolar pose HV (D,).

    Internally converts to (33,4) array, performs bbox-normalization,
    and calls encode_pose_from_array(...).
    """
    joint_array = np.zeros((33, 4), dtype=np.float32)
    for j, lm in enumerate(landmarks):
        joint_array[j, 0] = float(lm.x)
        joint_array[j, 1] = float(lm.y)
        joint_array[j, 2] = float(getattr(lm, "z", 0.0))
        joint_array[j, 3] = float(getattr(lm, "visibility", 0.0))

    return encode_pose_from_array(joint_array, dict_data, use_bbox=True)


# ---------------------------------------------------
# Bundle many pose HVs into one class hypervector
# ---------------------------------------------------
def bundle_pose_hvs(pose_hv_list):
    """Bundle many frame-level HVs into one class vector."""
    if len(pose_hv_list) == 0:
        raise ValueError("No pose HVs provided.")

    D = pose_hv_list[0].shape[0]
    acc = np.zeros(D, dtype=float)

    for hv in pose_hv_list:
        acc += hv

    return bipolar_sign(acc)
