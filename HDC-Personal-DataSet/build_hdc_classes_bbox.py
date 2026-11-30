# build_hdc_classes_bbox.py
import numpy as np
from pathlib import Path

from hdc_class_encoder import load_dictionary, encode_pose_from_array, bipolar_sign

# ========= CONFIG =========
DICT_JSON = Path(r"C:\Users\C00478780\Desktop\PoseClassification\HDC-Personal-DataSet\hdc_pose_dict_1024.json")

SITTING_TRAIN  = Path(r"C:\Users\C00478780\Desktop\PoseClassification\HDC-Personal-DataSet\sitting_train.npz")
STANDING_TRAIN = Path(r"C:\Users\C00478780\Desktop\PoseClassification\HDC-Personal-DataSet\standing_train.npz")

OUT_MODEL = Path(r"C:\Users\C00478780\Desktop\PoseClassification\HDC-Personal-DataSet\hdc_sit_stand_model_bbox_1024.npz")

LABELS = ["sitting", "standing"]
# ==========================


def build_class_hv_from_npz(npz_path, dict_data, label_name):
    """
    Load keypoints npz (poses (N,33,4)) -> encode each frame with bbox
    -> bundle to one class HV.
    """
    data = np.load(npz_path)
    poses = data["poses"]  # (N,33,4)
    N = poses.shape[0]

    print(f"\nBuilding class HV for '{label_name}' from: {npz_path}")
    print(f"  frames: {N}")

    D = dict_data["D"]
    acc = np.zeros(D, dtype=float)

    used = 0
    for i in range(N):
        arr = poses[i]  # (33,4)
        hv = encode_pose_from_array(arr, dict_data, use_bbox=True)
        acc += hv
        used += 1
        if (i + 1) % 50 == 0 or i == N - 1:
            print(f"  encoded {i+1}/{N} frames")

    if used == 0:
        raise RuntimeError(f"No usable frames for label '{label_name}'")

    class_hv = bipolar_sign(acc)
    return class_hv


def main():
    dict_data = load_dictionary(DICT_JSON)
    D = dict_data["D"]

    sitting_hv  = build_class_hv_from_npz(SITTING_TRAIN,  dict_data, "sitting")
    standing_hv = build_class_hv_from_npz(STANDING_TRAIN, dict_data, "standing")

    class_HVs = np.stack([sitting_hv, standing_hv], axis=0)

    OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_MODEL,
        D=np.array([D]),
        labels=np.array(LABELS),
        class_HVs=class_HVs
    )

    print("\n✅ BBox-normalized HDC sit/stand model saved to:")
    print(f"  {OUT_MODEL}")
    print("Labels order:", LABELS)


if __name__ == "__main__":
    main()
