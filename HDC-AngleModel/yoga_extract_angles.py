# yoga_extract_angles.py
#
# Extract joint angles from a Roboflow yoga classification dataset.
#
# Folder layout:
#   DATA_ROOT/
#       train/
#           adho mukha svanasana/
#               img1.jpg, img2.jpg, ...
#           bakasana/
#               ...
#       valid/
#           ...
#
# Output:
#   One CSV per split, with columns:
#     split, image, label,
#     left_shoulder_angle, right_shoulder_angle,
#     left_elbow_angle,   right_elbow_angle,
#     left_hip_angle,     right_hip_angle,
#     left_knee_angle,    right_knee_angle

from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp
import pandas as pd

# ---------- CONFIG ----------
DATA_ROOT = Path(
    r"C:\Users\C00478780\Downloads\Yoga Pose.v1-yoga_augmented.folder"
)  # <-- change to your yoga root
SPLIT = "train"   # "train" or "valid"
OUT_CSV = Path(r"C:\Users\C00478780\Desktop\PoseClassification\HDC-AngleModel\train_yoga_angles.csv")


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG"}
MIN_IMAGE_SIZE = 40  # skip tiny images
# ----------------------------

mp_pose = mp.solutions.pose


def angle(a, b, c) -> float:
    """Compute angle ABC (in degrees) from 2D points a,b,c."""
    a = np.array(a, np.float32)
    b = np.array(b, np.float32)
    c = np.array(c, np.float32)

    v1 = a - b
    v2 = c - b
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return np.nan

    cosang = float(np.dot(v1, v2) / (n1 * n2))
    cosang = max(-1.0, min(1.0, cosang))
    deg = float(np.degrees(np.arccos(cosang)))
    return deg


def main():
    split_dir = DATA_ROOT / SPLIT
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    rows = []

    print(f"[INFO] Extracting angles from split: {split_dir}")

    # Create one Pose instance and reuse (faster, fewer warnings)
    with mp_pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose:

        # Iterate class folders
        class_dirs = [d for d in split_dir.iterdir() if d.is_dir()]
        print(f"[INFO] Found {len(class_dirs)} classes")

        total_images = 0
        used_images = 0

        for class_dir in class_dirs:
            label = class_dir.name  # e.g. "adho mukha svanasana"
            img_paths = [
                p for p in class_dir.iterdir()
                if p.is_file() and p.suffix in IMG_EXTS
            ]

            print(f"[CLASS] {label}: {len(img_paths)} images")

            for img_path in img_paths:
                total_images += 1

                img = cv2.imread(str(img_path))
                if img is None:
                    continue

                h, w = img.shape[:2]
                if h < MIN_IMAGE_SIZE or w < MIN_IMAGE_SIZE:
                    continue

                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                results = pose.process(img_rgb)
                if not results.pose_landmarks:
                    continue

                lm = results.pose_landmarks.landmark
                if len(lm) != 33:
                    continue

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

                angles = {
                    "left_shoulder_angle": angle(LH, LS, LE),
                    "right_shoulder_angle": angle(RH, RS, RE),
                    "left_elbow_angle": angle(LS, LE, LW),
                    "right_elbow_angle": angle(RS, RE, RW),
                    "left_hip_angle": angle(LS, LH, LK),
                    "right_hip_angle": angle(RS, RH, RK),
                    "left_knee_angle": angle(LH, LK, LA),
                    "right_knee_angle": angle(RH, RK, RA),
                }

                row = {
                    "split": SPLIT,
                    "image": str(img_path.relative_to(DATA_ROOT)),
                    "label": label,
                    "img_width": w,
                    "img_height": h,
                }
                row.update(angles)
                rows.append(row)
                used_images += 1

            print(f"  -> used {used_images} / {total_images} images so far")

    if not rows:
        print("❌ No valid samples extracted.")
        return

    df = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    print(f"\n✅ Saved {len(df)} angle samples to:")
    print(f"  {OUT_CSV}")
    print("Label counts:", df["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
