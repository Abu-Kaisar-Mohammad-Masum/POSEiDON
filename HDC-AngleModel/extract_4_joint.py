"""
extract_joint_angles.py

Extract:
  - 8 joint angles
  - 8 joint (x,y) pixel coordinates
  - frame image width/height
  - rough bounding box
from multiple videos using MediaPipe Pose, and save to CSV.

Classes:
  - sitting
  - standing
  - reaching
  - squatting
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import mediapipe as mp

# -----------------------------
# Hardcoded paths / config
# -----------------------------

ROOT = Path(r"C:\Users\C00478780\Desktop\PoseClassification\HDC-AngleModel")

VIDEO_CONFIG = [
    ("sitting",  ROOT / "sitting-video.mp4"),
    ("standing", ROOT / "standing-video.mp4"),
    ("reaching", ROOT / "reaching-video.mp4"),
    ("squatting", ROOT / "squatting-video.mp4"),
]

OUTPUT_CSV = ROOT / "4extracted_angles.csv"

MIN_CONFIDENCE = 0.5

mp_pose = mp.solutions.pose


# -----------------------------
# Geometry helper
# -----------------------------

def angle_2d(a, b, c) -> float:
    """
    Compute angle ABC (in degrees).
    """
    a = np.array(a, dtype=np.float32)
    b = np.array(b, dtype=np.float32)
    c = np.array(c, dtype=np.float32)

    v1 = a - b
    v2 = c - b

    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return np.nan

    cosang = float(np.dot(v1, v2) / (n1 * n2))
    cosang = np.clip(cosang, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))


# -----------------------------
# Main extraction
# -----------------------------

def process_video(video_path: Path, label: str, pose) -> list:
    if not video_path.is_file():
        print(f"[WARN] Video not found: {video_path}")
        return []

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[WARN] Could not open: {video_path}")
        return []

    rows = []
    frame_idx = 0
    print(f"[INFO] Processing {label} video:\n  {video_path}")

    PL = mp_pose.PoseLandmark

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        img_h, img_w = frame.shape[:2]

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(frame_rgb)

        if not results.pose_landmarks:
            frame_idx += 1
            continue

        lm = results.pose_landmarks.landmark
        if len(lm) != 33:
            frame_idx += 1
            continue

        # Convert landmark coords
        def P(idx):
            p = lm[idx.value]
            return (p.x * img_w, p.y * img_h)

        # Positions
        LS, LE, LW = P(PL.LEFT_SHOULDER), P(PL.LEFT_ELBOW), P(PL.LEFT_WRIST)
        RS, RE, RW = P(PL.RIGHT_SHOULDER), P(PL.RIGHT_ELBOW), P(PL.RIGHT_WRIST)
        LH, LK, LA = P(PL.LEFT_HIP), P(PL.LEFT_KNEE), P(PL.LEFT_ANKLE)
        RH, RK, RA = P(PL.RIGHT_HIP), P(PL.RIGHT_KNEE), P(PL.RIGHT_ANKLE)

        # Angles
        angles = {
            "left_shoulder_angle":  angle_2d(LH, LS, LE),
            "right_shoulder_angle": angle_2d(RH, RS, RE),
            "left_elbow_angle":     angle_2d(LS, LE, LW),
            "right_elbow_angle":    angle_2d(RS, RE, RW),
            "left_hip_angle":       angle_2d(LS, LH, LK),
            "right_hip_angle":      angle_2d(RS, RH, RK),
            "left_knee_angle":      angle_2d(LH, LK, LA),
            "right_knee_angle":     angle_2d(RH, RK, RA),
        }

        # Bounding box from confidence-filtered landmarks
        xs, ys = [], []
        for p in lm:
            if p.visibility is not None and p.visibility >= MIN_CONFIDENCE:
                xs.append(p.x * img_w)
                ys.append(p.y * img_h)

        if xs and ys:
            xmin, xmax = min(xs), max(xs)
            ymin, ymax = min(ys), max(ys)
        else:
            xmin = ymin = 0.0
            xmax, ymax = float(img_w), float(img_h)

        # Hybrid model required joint (x,y)
        joint_xy = {
            "left_shoulder_x": LS[0], "left_shoulder_y": LS[1],
            "right_shoulder_x": RS[0], "right_shoulder_y": RS[1],
            "left_elbow_x": LE[0], "left_elbow_y": LE[1],
            "right_elbow_x": RE[0], "right_elbow_y": RE[1],
            "left_hip_x": LH[0], "left_hip_y": LH[1],
            "right_hip_x": RH[0], "right_hip_y": RH[1],
            "left_knee_x": LK[0], "left_knee_y": LK[1],
            "right_knee_x": RK[0], "right_knee_y": RK[1],
        }

        row = {
            "video": video_path.name,
            "frame_idx": frame_idx,
            "label": label,
            "img_width": img_w,
            "img_height": img_h,
            "bbox_xmin": xmin,
            "bbox_ymin": ymin,
            "bbox_width": xmax - xmin,
            "bbox_height": ymax - ymin,
        }

        row.update(angles)
        row.update(joint_xy)
        rows.append(row)

        frame_idx += 1

    cap.release()
    print(f"[INFO] {label}: collected {len(rows)} frames")
    return rows


def main():
    all_rows = []

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose:

        for label, path in VIDEO_CONFIG:
            all_rows.extend(process_video(path, label, pose))

    if not all_rows:
        print("❌ No frames extracted.")
        return

    df = pd.DataFrame(all_rows)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)

    print(f"[INFO] Saved dataset to:\n  {OUTPUT_CSV}")
    print(df.head())
    print(f"[INFO] Total rows: {len(df)}")
    print("[INFO] Label counts:", df["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
