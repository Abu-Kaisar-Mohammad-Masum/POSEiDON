# hdc_train_from_roboflow_downsample.py
import numpy as np
from pathlib import Path
from hdc_class_encoder import load_dictionary, encode_pose_from_array, bipolar_sign

# ========= CONFIG =========
DICT_JSON = Path(r"C:\Users\C00478780\Desktop\PoseClassification\HDC-Personal-DataSet\hdc_pose_dict_1024.json")
TRAIN_NPZ = Path(r"C:\Users\C00478780\Desktop\PoseClassification\HDC-Personal-DataSet\sitting and standing.v3i.coco\train_poses_per_person.npz")
OUT_MODEL = Path(r"C:\Users\C00478780\Desktop\PoseClassification\HDC-Personal-DataSet\hdc_roboflow_sitstand_model_downsampled_1024.npz")

rng = np.random.default_rng(42)
# ==========================


def main():
    dict_data = load_dictionary(DICT_JSON)
    D = dict_data["D"]

    data = np.load(TRAIN_NPZ)
    poses = data["poses"]       # (N, 33, 4)
    labels = data["labels"]      # (N,)

    labels = np.array([str(x) for x in labels])
    unique_labels = sorted(list(np.unique(labels)))

    print("Found labels:", unique_labels)

    # Group indices by label
    label_to_idx_list = {}
    for lbl in unique_labels:
        label_to_idx_list[lbl] = np.where(labels == lbl)[0]

    # Determine minimum count (smallest class size)
    sizes = {lbl: len(idx_list) for lbl, idx_list in label_to_idx_list.items()}
    print("Class sizes before balancing:", sizes)

    min_size = min(sizes.values())
    print("Downsampling all classes to:", min_size)

    # Downsample each class
    balanced_indices = []
    for lbl in unique_labels:
        idxs = label_to_idx_list[lbl]
        chosen = rng.choice(idxs, size=min_size, replace=False)
        balanced_indices.append(chosen)

    balanced_indices = np.concatenate(balanced_indices)
    rng.shuffle(balanced_indices)

    print("Total balanced samples:", len(balanced_indices))

    # Build class HVs
    class_HVs = {}
    for lbl in unique_labels:
        acc = np.zeros(D, dtype=float)

        selected_idxs = [i for i in balanced_indices if labels[i] == lbl]
        print(f"\nBuilding HV for label '{lbl}' using {len(selected_idxs)} samples")

        for count, i in enumerate(selected_idxs, 1):
            arr = poses[i]
            hv = encode_pose_from_array(arr, dict_data, use_bbox=True)   # IMPORTANT
            acc += hv

            if count % 50 == 0:
                print(f"  encoded {count}/{len(selected_idxs)} frames")

        class_HVs[lbl] = bipolar_sign(acc)

    # Stack in consistent order
    final_HVs = np.stack([class_HVs[lbl] for lbl in unique_labels], axis=0)

    OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        OUT_MODEL,
        D=np.array([D]),
        labels=np.array(unique_labels),
        class_HVs=final_HVs
    )

    print("\n✅ Downsampled HDC model saved to:")
    print(f"  {OUT_MODEL}")
    print("Labels order:", unique_labels)


if __name__ == "__main__":
    main()
