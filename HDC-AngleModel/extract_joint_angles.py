import math
import os
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd


### ============================
### HARD-CODED VIDEO PATHS
### ============================
SITTING_VIDEO = r"C:\Users\C00478780\Desktop\PoseClassification\HDC-AngleModel\sitting-video.mp4"
STANDING_VIDEO = r"C:\Users\C00478780\Desktop\PoseClassification\HDC-AngleModel\standing-video.mp4"

OUTPUT_CSV = r"C:\Users\C00478780\Desktop\PoseClassification\HDC-AngleModel\extracted_angles.csv"
### ============================


mp_pose = mp.solutions.pose


def calculate_angle(a, b, c):
    """Compute angle ABC (in degrees) from 2D points."""
    a = np.array(a, dtype=np.float32)
    b = np.array(b, dtype=np.float32)
    c = np.array(c, dtype=np.float32)

    v1 = a - b
    v2 = c - b

    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 < 1e-6 or norm2 < 1e-6:
        return np.nan

    cos_theta = np.dot(v1, v2) / (norm1 * norm2)
    cos_theta = max(-1.0, min(1.0, float(cos_theta)))

    angle = math.degrees(math.acos(cos_theta))
    if angle > 180:
        angle = 360 - angle

    return angle


def get_bbox_from_landmarks(landmarks, img_w, img_h):
    xs, ys = [], []
    for lm in landmarks:
        xs.append(lm.x * img_w)
        ys.append(lm.y * img_h)

    if not xs or not ys:
        return np.nan, np.nan, np.nan, np.nan

    return float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))


def process_video(video_path, label):
    rows = []
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open {video_path}")
        return rows

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose:

        frame_idx = 0
        vid_name = os.path.basename(video_path)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = pose.process(rgb)

            if not result.pose_landmarks:
                frame_idx += 1
                continue

            lm = result.pose_landmarks.landmark
            PL = mp_pose.PoseLandmark  # alias

            def XY(j):
                L = lm[j.value]
                return (L.x * w, L.y * h)

            # Left side
            LS, LE, LW = XY(PL.LEFT_SHOULDER), XY(PL.LEFT_ELBOW), XY(PL.LEFT_WRIST)
            LH, LK, LA = XY(PL.LEFT_HIP), XY(PL.LEFT_KNEE), XY(PL.LEFT_ANKLE)

            # Right side
            RS, RE, RW = XY(PL.RIGHT_SHOULDER), XY(PL.RIGHT_ELBOW), XY(PL.RIGHT_WRIST)
            RH, RK, RA = XY(PL.RIGHT_HIP), XY(PL.RIGHT_KNEE), XY(PL.RIGHT_ANKLE)

            # Compute 8 angles
            left_shoulder_angle = calculate_angle(LH, LS, LE)
            right_shoulder_angle = calculate_angle(RH, RS, RE)

            left_elbow_angle = calculate_angle(LS, LE, LW)
            right_elbow_angle = calculate_angle(RS, RE, RW)

            left_hip_angle = calculate_angle(LS, LH, LK)
            right_hip_angle = calculate_angle(RS, RH, RK)

            left_knee_angle = calculate_angle(LH, LK, LA)
            right_knee_angle = calculate_angle(RH, RK, RA)

            # Bounding box
            xmin, ymin, xmax, ymax = get_bbox_from_landmarks(lm, w, h)

            rows.append({
                "video": vid_name,
                "frame_idx": frame_idx,
                "label": label,
                "bbox_xmin": xmin,
                "bbox_ymin": ymin,
                "bbox_xmax": xmax,
                "bbox_ymax": ymax,
                "left_shoulder_angle": left_shoulder_angle,
                "right_shoulder_angle": right_shoulder_angle,
                "left_elbow_angle": left_elbow_angle,
                "right_elbow_angle": right_elbow_angle,
                "left_hip_angle": left_hip_angle,
                "right_hip_angle": right_hip_angle,
                "left_knee_angle": left_knee_angle,
                "right_knee_angle": right_knee_angle,
            })

            frame_idx += 1

    cap.release()
    return rows


if __name__ == "__main__":

    print(f"[INFO] Processing sitting video:\n  {SITTING_VIDEO}")
    sit_rows = process_video(SITTING_VIDEO, "sitting")

    print(f"[INFO] Processing standing video:\n  {STANDING_VIDEO}")
    stand_rows = process_video(STANDING_VIDEO, "standing")

    all_rows = sit_rows + stand_rows

    if not all_rows:
        print("[ERROR] No pose data extracted — check paths or MediaPipe installation.")
    else:
        df = pd.DataFrame(all_rows)
        print(df['label'].value_counts())
        df.to_csv(OUTPUT_CSV, index=False)
        print(f"[INFO] Saved joint angle dataset to:\n  {OUTPUT_CSV}")
        print(df.head())
        print(df.tail())
        
