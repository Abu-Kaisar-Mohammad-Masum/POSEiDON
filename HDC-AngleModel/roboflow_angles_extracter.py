# roboflow_extract_angles.py
import json
from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp
import pandas as pd

# ---------- CONFIG ----------
DATA_ROOT = Path(r"C:\Users\C00478780\Desktop\PoseClassification\HDC-Personal-DataSet\sitting and standing.v3i.coco")
SPLIT = "test"   # "train", "valid", or "test"
OUT_CSV = DATA_ROOT / f"{SPLIT}_angles.csv"

MIN_BOX_SIZE = 40
MARGIN = 10
# ----------------------------

mp_pose = mp.solutions.pose


def load_coco_annotations(json_path: Path):
    with open(json_path, "r") as f:
        data = json.load(f)
    images = {img["id"]: img for img in data["images"]}
    categories = {cat["id"]: cat["name"] for cat in data["categories"]}
    annotations = data["annotations"]
    return images, categories, annotations


def angle(a, b, c):
    """Compute angle ABC from 2D points. Returns 0–180 or NaN."""
    a = np.array(a, np.float32)
    b = np.array(b, np.float32)
    c = np.array(c, np.float32)

    v1 = a - b
    v2 = c - b
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return np.nan

    cosang = np.dot(v1, v2) / (n1 * n2)
    cosang = np.clip(cosang, -1.0, 1.0)
    deg = np.degrees(np.arccos(cosang))
    return float(deg)


def extract_angles_from_crop(crop):
    """Run MediaPipe Pose on crop and compute 8 joint angles."""
    h, w, _ = crop.shape
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

    with mp_pose.Pose(static_image_mode=True,
                      model_complexity=1,
                      enable_segmentation=False) as pose:

        result = pose.process(crop_rgb)
        if not result.pose_landmarks:
            return None

        lm = result.pose_landmarks.landmark
        if len(lm) != 33:
            return None

        def P(idx):
            p = lm[idx.value]
            return (p.x * w, p.y * h)

        PL = mp_pose.PoseLandmark

        # Left side
        LS, LE, LW = P(PL.LEFT_SHOULDER), P(PL.LEFT_ELBOW), P(PL.LEFT_WRIST)
        LH, LK, LA = P(PL.LEFT_HIP), P(PL.LEFT_KNEE), P(PL.LEFT_ANKLE)

        # Right side
        RS, RE, RW = P(PL.RIGHT_SHOULDER), P(PL.RIGHT_ELBOW), P(PL.RIGHT_WRIST)
        RH, RK, RA = P(PL.RIGHT_HIP), P(PL.RIGHT_KNEE), P(PL.RIGHT_ANKLE)

        return {
            "left_shoulder_angle": angle(LH, LS, LE),
            "right_shoulder_angle": angle(RH, RS, RE),
            "left_elbow_angle": angle(LS, LE, LW),
            "right_elbow_angle": angle(RS, RE, RW),
            "left_hip_angle": angle(LS, LH, LK),
            "right_hip_angle": angle(RS, RH, RK),
            "left_knee_angle": angle(LH, LK, LA),
            "right_knee_angle": angle(RH, RK, RA),
        }


def main():
    split_dir = DATA_ROOT / SPLIT
    json_path = split_dir / "_annotations.coco.json"

    images, categories, anns = load_coco_annotations(json_path)

    rows = []

    print(f"Using COCO annotations: {json_path}")
    print(f"Total annotations: {len(anns)}")

    for idx, ann in enumerate(anns):
        img_id = ann["image_id"]
        cat_id = ann["category_id"]
        bbox = ann["bbox"]  # [x,y,w,h]

        label = categories[cat_id]  # e.g. sitting/standing

        img_info = images[img_id]
        img_path = split_dir / img_info["file_name"]
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        x, y, w, h = map(int, bbox)
        if w < MIN_BOX_SIZE or h < MIN_BOX_SIZE:
            continue

        # Crop person
        H, W = img.shape[:2]
        x0 = max(0, x - MARGIN)
        y0 = max(0, y - MARGIN)
        x1 = min(W, x + w + MARGIN)
        y1 = min(H, y + h + MARGIN)

        crop = img[y0:y1, x0:x1]
        if crop.size == 0:
            continue

        angles = extract_angles_from_crop(crop)
        if angles is None:
            continue

        row = {
            "image": img_info["file_name"],
            "label": label,
            "bbox_xmin": x0,
            "bbox_ymin": y0,
            "bbox_xmax": x1,
            "bbox_ymax": y1,
        }
        row.update(angles)
        rows.append(row)

        if (idx + 1) % 100 == 0:
            print(f"Processed {idx+1}/{len(anns)}")

    if not rows:
        print("❌ No valid samples extracted.")
        return

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    print(f"\n✅ Saved {len(df)} angle samples to:")
    print(f"  {OUT_CSV}")
    print("Label counts:", df["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
