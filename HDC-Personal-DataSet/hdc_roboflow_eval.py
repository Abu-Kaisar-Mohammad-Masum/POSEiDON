import numpy as np
from pathlib import Path

from hdc_class_encoder import load_dictionary, encode_pose_from_array

# ------------- CONFIG -------------
DICT_JSON = Path(r"C:\Users\C00478780\Desktop\PoseClassification\HDC-Personal-DataSet\hdc_pose_dict_1024.json")

MODEL_NPZ = Path(r"C:\Users\C00478780\Desktop\PoseClassification\HDC-Personal-DataSet\hdc_roboflow_sitstand_model_downsampled_1024.npz")

TEST_NPZ  = Path(r"C:\Users\C00478780\Desktop\PoseClassification\HDC-Personal-DataSet\sitting and standing.v3i.coco\test_poses_per_person.npz")
# ----------------------------------


def cosine(a, b):
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def main():
    # Load dictionary
    dict_data = load_dictionary(DICT_JSON)

    # Load HDC model
    model = np.load(MODEL_NPZ)
    class_HVs = model["class_HVs"]   # (C,D)
    model_labels = [str(x) for x in model["labels"]]
    C = class_HVs.shape[0]

    print("Model labels:", model_labels)
    print("class_HVs shape:", class_HVs.shape)

    # Label -> index mapping from model
    label_to_idx = {lbl: i for i, lbl in enumerate(model_labels)}

    # Load test data
    data = np.load(TEST_NPZ)
    poses = data["poses"]    # (N,33,4)
    labels = data["labels"]  # (N,)
    labels = np.array([str(x) for x in labels])

    N = poses.shape[0]
    print(f"\nLoaded TEST set with {N} samples")

    # Confusion matrix: rows = true, cols = pred
    conf = np.zeros((C, C), dtype=int)
    correct = 0

    # Per-class counts
    true_counts = np.zeros((C,), dtype=int)
    correct_per_class = np.zeros((C,), dtype=int)

    for i in range(N):
        arr = poses[i]     # (33,4)
        true_label = labels[i]

        if true_label not in label_to_idx:
            # Ignore unknown label
            continue

        true_idx = label_to_idx[true_label]

        hv = encode_pose_from_array(arr, dict_data, use_bbox=True)

        sims = [cosine(hv, class_HVs[k]) for k in range(C)]
        pred_idx = int(np.argmax(sims))

        conf[true_idx, pred_idx] += 1
        true_counts[true_idx] += 1
        if pred_idx == true_idx:
            correct += 1
            correct_per_class[true_idx] += 1

        if i < 5:
            print(f"Sample {i}: true={true_label}, sims={sims}, pred={model_labels[pred_idx]}")

    print("\n====================")
    print("  CONFUSION MATRIX")
    print("====================")
    print("rows = true, cols = predicted")
    print("      ", "  ".join(f"{lbl[:4]:>6}" for lbl in model_labels))
    for ti, lbl in enumerate(model_labels):
        row = "  ".join(f"{conf[ti, pj]:6d}" for pj in range(C))
        print(f"{lbl[:6]:>6} {row}")

    total_used = int(true_counts.sum())
    if total_used > 0:
        overall_acc = correct / total_used
    else:
        overall_acc = 0.0

    print("\nPer-class accuracy:")
    for i, lbl in enumerate(model_labels):
        if true_counts[i] > 0:
            acc_i = correct_per_class[i] / true_counts[i]
            print(f"  {lbl:10s}: {correct_per_class[i]}/{true_counts[i]} = {acc_i:.3f}")
        else:
            print(f"  {lbl:10s}: no test samples")

    print("\nOverall accuracy:")
    print(f"  {correct}/{total_used} = {overall_acc:.3f}\n")


if __name__ == "__main__":
    main()
