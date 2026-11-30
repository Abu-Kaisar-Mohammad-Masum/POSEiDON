# extract_video_keypoints.py
import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path

# ========== CONFIG ==========
# Set these to your actual video and output paths:
VIDEO_PATH = Path(
    r"C:\Users\C00478780\Desktop\PoseClassification\HDC-Personal-DataSet\standing-video.mp4"
)
OUT_NPZ = Path(
    r"C:\Users\C00478780\Desktop\PoseClassification\HDC-Personal-DataSet\standing_keypoints_stride5.npz"
)

FRAME_STRIDE = 5   # keep every 5th frame
# ============================

mp_pose = mp.solutions.pose

def extract_poses_from_video(video_path: Path, frame_stride: int = 5):
    """
    Run MediaPipe Pose on a full video, sampling every 'frame_stride' frames.

    Returns:
      poses:      np.ndarray of shape (N, 33, 4), where last dim = [x, y, z, visibility]
      frame_idx:  np.ndarray of shape (N,), original frame indices
      timestamps: np.ndarray of shape (N,), timestamps in seconds
      width:      int, video frame width
      height:     int, video frame height
      fps:        float, original video FPS
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 30.0  # fallback if metadata missing

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video: {video_path}")
    print(f"  Resolution: {width} x {height}")
    print(f"  FPS: {fps:.2f}")
    print(f"  Total frames: {total_frames}")
    print(f"  Using frame stride: {frame_stride}")

    all_poses = []
    all_frame_idx = []
    all_timestamps = []

    frame_idx = 0

    with mp_pose.Pose(static_image_mode=False,
                      model_complexity=1,
                      enable_segmentation=False) as pose:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_stride != 0:
                frame_idx += 1
                continue

            # BGR -> RGB for MediaPipe
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Run pose estimator
            results = pose.process(frame_rgb)

            if not results.pose_landmarks:
                frame_idx += 1
                continue

            lms = results.pose_landmarks.landmark
            if len(lms) != 33:
                frame_idx += 1
                continue

            # Store [x, y, z, vis] for 33 landmarks
            arr = np.zeros((33, 4), dtype=np.float32)
            for i, lm in enumerate(lms):
                # MediaPipe gives normalized x,y in [0,1], z in normalized depth
                arr[i, 0] = float(lm.x)
                arr[i, 1] = float(lm.y)
                arr[i, 2] = float(lm.z)
                arr[i, 3] = float(lm.visibility)

            all_poses.append(arr)
            all_frame_idx.append(frame_idx)
            all_timestamps.append(frame_idx / fps)

            if len(all_poses) % 50 == 0:
                print(f"  Collected {len(all_poses)} frames so far...")

            frame_idx += 1

    cap.release()

    if len(all_poses) == 0:
        print("⚠️ No valid pose frames collected.")
        poses = np.zeros((0, 33, 4), dtype=np.float32)
    else:
        poses = np.stack(all_poses, axis=0)

    frame_idx_arr = np.array(all_frame_idx, dtype=np.int32)
    timestamps_arr = np.array(all_timestamps, dtype=np.float32)

    print(f"Done. Collected {poses.shape[0]} pose frames.")
    return poses, frame_idx_arr, timestamps_arr, width, height, fps


def main():
    poses, frame_idx, timestamps, width, height, fps = extract_poses_from_video(
        VIDEO_PATH, FRAME_STRIDE
    )

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_NPZ,
        poses=poses,              # (N, 33, 4)
        frame_idx=frame_idx,      # (N,)
        timestamps=timestamps,    # (N,)
        width=np.array([width]),
        height=np.array([height]),
        fps=np.array([fps])
    )

    print(f"Saved keypoints to: {OUT_NPZ}")


if __name__ == "__main__":
    main()
