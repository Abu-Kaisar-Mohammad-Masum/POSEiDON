# hdc_infer_single_image.py

import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path

from hdc_class_encoder import load_dictionary, encode_pose, bipolar_sign

# ========= CONFIG =========
DICT_JSON = Path(r"C:\Users\C00478780\Desktop\PoseClassification\HDC-Personal-DataSet\hdc_pose_dict_1024.json")
MODEL_NPZ = Path(r"C:\Users\C00478780\Desktop\PoseClassification\HDC-Personal-DataSet\hdc_sit_stand_model_1024.npz")
IMAGE_PATH = Path(r"C:\Users\C00478780\Desktop\PoseClassification\HDC-Personal-DataSet\000174_jpg.rf.adab917ec47f6697e9e8e825ac2ff158.jpg")
OUT_IMAGE = Path(r"C:\Users\C00478780\Desktop\PoseClassification\HDC-Personal-DataSet\test_frame_with_keypoints.png")
# ==========================

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

def cosine(a, b):
    a = a.astype(float)
    b = b.astype(float)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))

def run_mediapipe_pose_on_image(image_bgr):
    """
    Runs MediaPipe Pose on one BGR image.
    Returns:
      - list of 33 landmarks (if successful)
      - width, height
      - image_with_keypoints (BGR)
    """
    h, w = image_bgr.shape[:2]
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    with mp_pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        enable_segmentation=False
    ) as pose:
        results = pose.process(image_rgb)

    if not results.pose_landmarks:
        return None, w, h, image_bgr  # unchanged image

    # Draw landmarks & skeleton on a copy
    annotated = image_bgr.copy()
    mp_drawing.draw_landmarks(
        annotated,
        results.pose_landmarks,
        mp_pose.POSE_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=2),
        mp_drawing.DrawingSpec(color=(0,0,255), thickness=2)
    )

    return results.pose_landmarks.landmark, w, h, annotated


def main():
    # --- Load dictionary + model ---
    dict_data = load_dictionary(DICT_JSON)
    model = np.load(MODEL_NPZ)
    labels = model["labels"].tolist()
    class_HVs = model["class_HVs"]

    # --- Load image ---
    frame = cv2.imread(str(IMAGE_PATH))
    if frame is None:
        print(f"❌ Could not read: {IMAGE_PATH}")
        return

    landmarks, w, h, annotated = run_mediapipe_pose_on_image(frame)

    if landmarks is None:
        print("❌ No pose detected in image.")
        return

    # Save the annotated image
    cv2.imwrite(str(OUT_IMAGE), annotated)
    print(f"✔ Keypoint image saved to:\n  {OUT_IMAGE}")

    # Show the image
    cv2.namedWindow("Pose Keypoints", cv2.WINDOW_NORMAL)
    cv2.imshow("Pose Keypoints", annotated)
    cv2.resizeWindow("Pose Keypoints", annotated.shape[1], annotated.shape[0])

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # --- Encode pose ---
    pose_hv = encode_pose(landmarks, w, h, dict_data)

    # --- Compute similarities ---
    sims = [cosine(pose_hv, class_HVs[i]) for i in range(len(labels))]
    for lbl, s in zip(labels, sims):
        print(f"Similarity to {lbl:10s}: {s:.4f}")

    pred = labels[int(np.argmax(sims))]
    print("\n===========================")
    print(" Predicted class:", pred)
    print("===========================")


if __name__ == "__main__":
    main()
