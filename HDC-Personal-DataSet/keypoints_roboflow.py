# roboflow_extract_keypoints.py
import json
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp

# ---------- CONFIG ----------
DATA_ROOT = Path(r"C:\Users\C00478780\Desktop\PoseClassification\HDC-Personal-DataSet\sitting and standing.v3i.coco")  
SPLIT = "test"   # "train", "valid", or "test"

OUT_NPZ = DATA_ROOT / f"{SPLIT}_poses_per_person.npz"

MIN_BOX_SIZE = 40   # skip very tiny person boxes (in pixels)
MARGIN = 10         # margin (pixels) around bbox when cropping
# ----------------------------

mp_pose = mp.solutions.pose


def load_coco_annotations(json_path: Path):
    with open(json_path, "r") as f:
        data = json.load(f)
    images = {img["id"]: img for img in data["images"]}
    categories = {cat["id"]: cat["name"] for cat in data["categories"]}
    annotations = data["annotations"]
    return images, categories, annotations


def main():
    split_dir = DATA_ROOT / SPLIT
    json_path = split_dir / "_annotations.coco.json"
    images, categories, anns = load_coco_annotations(json_path)

    pose_list = []    # each (33,4) array
    label_list = []   # each is "sitting" or "standing"

    print(f"Using COCO annotations: {json_path}")
    print(f"Total annotations (persons): {len(anns)}")

    with mp_pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        enable_segmentation=False
    ) as pose:

        for idx, ann in enumerate(anns):
            img_id = ann["image_id"]
            cat_id = ann["category_id"]
            bbox = ann["bbox"]  # [x, y, w, h] in pixels

            label_name = categories[cat_id]  # should be "sitting"/"standing"

            img_info = images[img_id]
            img_path = split_dir / img_info["file_name"]

            img = cv2.imread(str(img_path))
            if img is None:
                continue

            x, y, w, h = bbox
            x, y, w, h = int(x), int(y), int(w), int(h)

            if w < MIN_BOX_SIZE or h < MIN_BOX_SIZE:
                continue

            # Crop person bbox with margin
            h_img, w_img = img.shape[:2]
            x0 = max(0, x - MARGIN)
            y0 = max(0, y - MARGIN)
            x1 = min(w_img, x + w + MARGIN)
            y1 = min(h_img, y + h + MARGIN)

            crop = img[y0:y1, x0:x1]
            if crop.size == 0:
                continue

            # Run MediaPipe Pose on the crop
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            results = pose.process(crop_rgb)
            if not results.pose_landmarks:
                continue

            lm = results.pose_landmarks.landmark
            if len(lm) != 33:
                continue

            # Build (33,4) array: [x,y,z,visibility]
            # Here x,y are normalized to the CROP (person box),
            # which is fine; our encoder can still apply bbox-normalization.
            arr = np.zeros((33, 4), dtype=np.float32)
            for j in range(33):
                arr[j, 0] = lm[j].x   # normalized [0,1] in crop
                arr[j, 1] = lm[j].y
                arr[j, 2] = lm[j].z
                arr[j, 3] = lm[j].visibility

            pose_list.append(arr)
            label_list.append(label_name)

            if (idx + 1) % 100 == 0:
                print(f"Processed {idx+1}/{len(anns)} annotations...")

    if not pose_list:
        print("❌ No valid pose samples extracted.")
        return

    pose_arr = np.stack(pose_list, axis=0)  # (N,33,4)
    labels_np = np.array(label_list)

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_NPZ,
        poses=pose_arr,
        labels=labels_np
    )

    print(f"\n✅ Saved {pose_arr.shape[0]} pose samples to:")
    print(f"  {OUT_NPZ}")
    print("Label distribution:", {lbl: int((labels_np == lbl).sum()) for lbl in np.unique(labels_np)})


if __name__ == "__main__":
    main()
