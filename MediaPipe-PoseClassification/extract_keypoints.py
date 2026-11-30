import csv, os
from pathlib import Path
import numpy as np
import cv2
import mediapipe as mp

# ========= CONFIG =========
DATA_ROOT = r"C:\Users\C00478780\Desktop\MediaPipe-PoseClassification"
MANIFEST = Path(DATA_ROOT) / "manifest.csv"
OUT_TRAIN = Path(DATA_ROOT) / "features_train.csv"
OUT_VAL   = Path(DATA_ROOT) / "features_val.csv"
VIS_THR = 0.5  # landmarks with visibility < VIS_THR will be treated as missing (zeros)
# =========================

mp_pose = mp.solutions.pose

# Fixed landmark order (MediaPipe/MLKit 33 points)
LM_IDS = list(range(33))

def load_image(path: Path):
    img = cv2.imread(str(path))
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def extract_landmarks(img_rgb, pose):
    res = pose.process(img_rgb)
    if not res.pose_landmarks:
        return None
    return res.pose_landmarks.landmark

def safe_get_xyvz(lm_list, idx):
    lm = lm_list[idx]
    return float(lm.x), float(lm.y), float(lm.z), float(lm.visibility)

def normalize_features(lm_list, w, h, vis_thr=VIS_THR):
    """
    Returns a flattened feature vector:
      [ (x_i - hipC_x)/S, (y_i - hipC_y)/S, (z_i / S), vis_i_masked ]  for i in 33
    where S = distance(hip_center, shoulder_center) in pixels (scale).
    Low-visibility joints (< vis_thr) are zeroed (positions & vis set to 0).
    """
    # Convert normalized coords (0..1) to pixels for stability
    xs, ys, zs, vs = [], [], [], []
    for i in LM_IDS:
        x, y, z, v = safe_get_xyvz(lm_list, i)
        xs.append(x * w); ys.append(y * h); zs.append(z * w)  # scale z by width (heuristic)
        vs.append(v)

    xs, ys, zs, vs = map(np.asarray, (xs, ys, zs, vs))

    # Key anchors (use same indices in MLKit/MediaPipe schema)
    LEFT_HIP, RIGHT_HIP = 23, 24
    LEFT_SH, RIGHT_SH = 11, 12

    # If anchors are missing, bail out with None
    if vs[LEFT_HIP] < vis_thr or vs[RIGHT_HIP] < vis_thr or vs[LEFT_SH] < vis_thr or vs[RIGHT_SH] < vis_thr:
        return None

    hip_cx = 0.5 * (xs[LEFT_HIP] + xs[RIGHT_HIP])
    hip_cy = 0.5 * (ys[LEFT_HIP] + ys[RIGHT_HIP])
    sh_cx  = 0.5 * (xs[LEFT_SH] + xs[RIGHT_SH])
    sh_cy  = 0.5 * (ys[LEFT_SH] + ys[RIGHT_SH])

    # Scale: hip-to-shoulder distance (pixels); clamp to avoid div-by-zero
    S = np.hypot(sh_cx - hip_cx, sh_cy - hip_cy)
    S = max(S, 1e-6)

    # Translate to hip-center and scale
    nx = (xs - hip_cx) / S
    ny = (ys - hip_cy) / S
    nz = zs / S

    # Mask low-visibility joints
    mask = (vs >= vis_thr).astype(np.float32)  # 1 = good, 0 = missing
    nx *= mask; ny *= mask; nz *= mask
    v_masked = mask  # optional: keep original vis as well; we use a clean 0/1 mask

    # Flatten in a stable order (x,y,z,mask) per joint
    feats = []
    for i in LM_IDS:
        feats.extend([nx[i], ny[i], nz[i], v_masked[i]])
    return np.array(feats, dtype=np.float32)

def read_manifest(manifest_path: Path):
    rows = []
    with open(manifest_path, "r", newline="") as f:
        for i, row in enumerate(csv.reader(f)):
            if i == 0:
                # expect header: relative_path,label,split
                continue
            rel, label, split = row
            rows.append((rel, label, split))
    return rows

def main():
    items = read_manifest(MANIFEST)

    # Prepare writers
    def start_writer(out_path: Path):
        # header: split,label,f0...fN
        # 33 joints * 4 (x,y,z,mask) = 132 features
        header = ["split", "label"] + [f"f{i}" for i in range(33*4)]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        f = open(out_path, "w", newline="")
        w = csv.writer(f)
        w.writerow(header)
        return f, w

    f_train, w_train = start_writer(OUT_TRAIN)
    f_val,   w_val   = start_writer(OUT_VAL)

    # Pose model
    with mp_pose.Pose(static_image_mode=True, model_complexity=1) as pose:
        ok_train = ok_val = 0
        skip_train = skip_val = 0

        for rel, label, split in items:
            img_path = Path(DATA_ROOT) / rel
            # load image (RGB)
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                (skip_train if split=="train" else skip_val).__add__(1)
                continue
            h, w = img_bgr.shape[:2]
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            lms = extract_landmarks(img_rgb, pose)
            if lms is None:
                if split == "train": skip_train += 1
                else: skip_val += 1
                continue

            feats = normalize_features(lms, w, h, vis_thr=VIS_THR)
            if feats is None:
                if split == "train": skip_train += 1
                else: skip_val += 1
                continue

            row = [split, label] + feats.tolist()
            if split == "train":
                w_train.writerow(row); ok_train += 1
            else:
                w_val.writerow(row);   ok_val += 1

    f_train.close(); f_val.close()
    print(f"Done.\n  Train: kept={ok_train}, skipped={skip_train}\n  Val:   kept={ok_val}, skipped={skip_val}")
    print(f"Outputs:\n  {OUT_TRAIN}\n  {OUT_VAL}")

if __name__ == "__main__":
    main()
