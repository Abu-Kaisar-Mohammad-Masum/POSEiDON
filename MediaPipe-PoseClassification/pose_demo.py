# pose_demo.py
# Requirements (already in your env):
#   pip install mediapipe==0.10.14 opencv-python numpy

import cv2, time, math, collections
import numpy as np
import mediapipe as mp

# ---------- Pose setup ----------
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(
    model_complexity=1,          # 0/1/2; 1 is a nice balance
    enable_segmentation=False,
    smooth_landmarks=True
)

# ---------- Helpers ----------
def angle(a, b, c):
    """Angle at point b (degrees) given 3 points (x,y)."""
    a, b, c = np.array(a[:2]), np.array(b[:2]), np.array(c[:2])
    ba = a - b
    bc = c - b
    den = (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    cosang = float(np.dot(ba, bc) / den)
    cosang = max(-1.0, min(1.0, cosang))
    return math.degrees(math.acos(cosang))

def euclid(p, q):
    p, q = np.array(p[:2]), np.array(q[:2])
    return float(np.linalg.norm(p - q))

def normalize_to_pixels(points_dict, image_w, image_h):
    """Convert mediapipe normalized coords -> pixel coords for stability."""
    out = {}
    for k, lm in points_dict.items():
        out[k] = (lm.x * image_w, lm.y * image_h)
    return out

# Temporal buffers for ankle motion (used to detect walking)
BUF_FRAMES = 12  # ~0.4s at 30 FPS; adjust if your FPS differs
ankle_left_hist = collections.deque(maxlen=BUF_FRAMES)
ankle_right_hist = collections.deque(maxlen=BUF_FRAMES)

def classify_pose(landmarks_px):
    """
    Heuristic classes: 'sitting', 'standing', 'walking', 'unknown'
    Input: dict of pixel coords for key joints.
    """
    need = ["left_hip","right_hip","left_knee","right_knee",
            "left_ankle","right_ankle","left_shoulder","right_shoulder"]
    if any(k not in landmarks_px for k in need):
        return "unknown"

    LHIP = landmarks_px["left_hip"]; RHIP = landmarks_px["right_hip"]
    LKNE = landmarks_px["left_knee"]; RKNE = landmarks_px["right_knee"]
    LANK = landmarks_px["left_ankle"]; RANK = landmarks_px["right_ankle"]
    LSH  = landmarks_px["left_shoulder"]; RSH  = landmarks_px["right_shoulder"]

    hip_c = ((LHIP[0]+RHIP[0])/2, (LHIP[1]+RHIP[1])/2)
    sh_c  = ((LSH[0]+RSH[0])/2, (LSH[1]+RSH[1])/2)

    # Torso length as scale reference
    torso_len = euclid(hip_c, sh_c) + 1e-6

    # Knee angles (hip-knee-ankle)
    knee_left_angle  = angle(LHIP, LKNE, LANK)
    knee_right_angle = angle(RHIP, RKNE, RANK)
    knee_angle_min = min(knee_left_angle, knee_right_angle)

    # Vertical span hip↔shoulder (in px)
    vertical_span = abs(sh_c[1] - hip_c[1])

    # Ankle motion (normalized px/frame)
    def avg_speed(hist):
        if len(hist) < 3: return 0.0
        dist = 0.0
        for i in range(1, len(hist)):
            dist += euclid(hist[i-1], hist[i])
        return (dist / (len(hist)-1)) / torso_len

    left_speed = avg_speed(ankle_left_hist)
    right_speed = avg_speed(ankle_right_hist)
    ankle_motion = max(left_speed, right_speed)

    # ---- thresholds (tweak for your space/camera) ----
    SITTING_KNEE_THR  = 150.0     # bent if < 150°
    SITTING_TORSO_THR = 0.7       # hip-shoulder vertical span / torso_len
    WALK_SPEED_THR    = 0.06      # ankle norm speed for walking
    STAND_KNEE_THR    = 165.0     # very straight legs

    # classify
    if ankle_motion > WALK_SPEED_THR and knee_angle_min > 150:
        return "walking"

    if knee_angle_min < SITTING_KNEE_THR and (vertical_span / torso_len) < SITTING_TORSO_THR:
        return "sitting"

    if knee_angle_min >= STAND_KNEE_THR and ankle_motion < (WALK_SPEED_THR * 0.5):
        return "standing"

    return "unknown"

# ---------- Webcam loop ----------
cap = cv2.VideoCapture(0)
# Optional: pick a reasonable res; mediapipe works fine on 720p
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

last_ts = time.time()
fps_disp = 0.0

try:
    while True:
        ok, frame = cap.read()
        if not ok:
            print("❌ Could not read from camera.")
            break

        # Mediapipe expects RGB
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = pose.process(image_rgb)

        h, w = frame.shape[:2]
        label = "no person"

        if result.pose_landmarks:
            # Draw landmarks
            mp_drawing.draw_landmarks(
                frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing.DrawingSpec(thickness=2, circle_radius=2),
                connection_drawing_spec=mp_drawing.DrawingSpec(thickness=2)
            )

            # Extract required joints
            idx = mp_pose.PoseLandmark
            lm = result.pose_landmarks.landmark
            subset = {
                "left_hip": lm[idx.LEFT_HIP.value],
                "right_hip": lm[idx.RIGHT_HIP.value],
                "left_knee": lm[idx.LEFT_KNEE.value],
                "right_knee": lm[idx.RIGHT_KNEE.value],
                "left_ankle": lm[idx.LEFT_ANKLE.value],
                "right_ankle": lm[idx.RIGHT_ANKLE.value],
                "left_shoulder": lm[idx.LEFT_SHOULDER.value],
                "right_shoulder": lm[idx.RIGHT_SHOULDER.value],
            }
            pts_px = normalize_to_pixels(subset, w, h)

            # Update temporal buffers for walking detection
            ankle_left_hist.append(pts_px["left_ankle"])
            ankle_right_hist.append(pts_px["right_ankle"])

            # Classify
            label = classify_pose(pts_px)

        # FPS (simple)
        now = time.time()
        dt = now - last_ts
        if dt > 0:
            fps_disp = 1.0 / dt
        last_ts = now

        # Overlay
        cv2.rectangle(frame, (8, 8), (360, 84), (0, 0, 0), -1)
        cv2.putText(frame, f"Pose: {label}", (16, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2)
        cv2.putText(frame, f"FPS: {fps_disp:.1f}  (Q to quit)", (16, 74),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

        cv2.imshow("Pose Estimator + Quick Classifier", frame)
        if (cv2.waitKey(1) & 0xFF) in (ord('q'), ord('Q')):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
