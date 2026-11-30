import cv2
import mediapipe as mp
import os

# -------------------------------
# Hardcoded paths – EDIT THESE
# -------------------------------
INPUT_IMAGE = "PoseClassifier/Example_Pose_Estimation.webp"
OUTPUT_IMAGE = "PoseClassifier/Example_Pose_Estimation_Skeleton.webp"
# -------------------------------

mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_pose = mp.solutions.pose


def run_pose_on_image():
    # Load image
    image_bgr = cv2.imread(INPUT_IMAGE)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image at: {INPUT_IMAGE}")

    h, w, _ = image_bgr.shape

    # MediaPipe requires RGB
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    # MediaPipe Pose (static image mode)
    with mp_pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
    ) as pose:
        results = pose.process(image_rgb)

        if not results.pose_landmarks:
            print("No pose detected. Saving original image.")
            cv2.imwrite(OUTPUT_IMAGE, image_bgr)
            return

        # Draw skeleton on top of image
        mp_drawing.draw_landmarks(
            image_rgb,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
        )

        # (Bounding box code removed — no rectangle drawn)

        # Convert back to BGR for saving
        output_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        cv2.imwrite(OUTPUT_IMAGE, output_bgr)
        print(f"Saved pose overlay image to: {OUTPUT_IMAGE}")


if __name__ == "__main__":
    run_pose_on_image()
