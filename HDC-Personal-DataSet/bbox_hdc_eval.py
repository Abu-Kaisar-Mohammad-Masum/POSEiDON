# hdc_evaluate_test_accuracy_bbox.py
import numpy as np
from pathlib import Path

from hdc_class_encoder import load_dictionary, encode_pose_from_array

# ---------------- CONFIG ----------------
DICT_JSON = Path(r"C:\Users\C00478780\Desktop\PoseClassification\HDC-Personal-DataSet\hdc_pose_dict_1024.json")

# NEW bbox-based model:
MODEL_NPZ = Path(r"C:\Users\C00478780\Desktop\PoseClassification\HDC-Personal-DataSet\hdc_sit_stand_model_bbox_1024.npz")

SITTING_TEST  = Path(r"C:\Users\C00478780\Desktop\PoseClassification\HDC-Personal-DataSet\sitting_test.npz")
STANDING_TEST = Path(r"C:\Users\C00478780\Desktop\PoseClassification\HDC-Personal-DataSet\standing_test.npz")

LABELS = ["sitting", "standing"]  # order must match class_HVs rows
# ----------------------------------------


# ---------------- UTILS -----------------
def cosine(a, b):
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def evaluate_split(npz_path, dict_data, class_HVs, true_label_index):
    """
    Evaluate a test split (e.g., sitting_test.npz) using bbox-normalized
    encode_pose_from_array.

    Returns: (num_correct, num_total)
    """
    data = np.load(npz_path)
    poses = data["poses"]  # shape (N,33,4)
    N = poses.shape[0]

    correct = 0
    total = 0

    print(f"\n=== Evaluating: {npz_path.name} ({N} samples) ===")

    for i in range(N):
        arr = poses[i]  # (33,4) [x,y,z,vis] in full-frame normalized coords

        # Encode test pose --> HV(D) with bbox normalization
        hv = encode_pose_from_array(arr, dict_data, use_bbox=True)

        # Compare to class HVs
        sims = [cosine(hv, class_HVs[k]) for k in range(len(LABELS))]
        pred_idx = int(np.argmax(sims))

        total += 1
        correct += int(pred_idx == true_label_index)

        if i < 5:  # print first few for sanity
            print(f"Sample {i}: sims={sims}, pred={LABELS[pred_idx]}")

    return correct, total
# ----------------------------------------


def main():
    # Load dictionary + bbox-normalized class HV model
    dict_data = load_dictionary(DICT_JSON)

    model = np.load(MODEL_NPZ)
    class_HVs = model["class_HVs"]  # shape (2,D)

    print("Loaded HDC bbox model with labels:", LABELS)
    print("Class_HVs shape:", class_HVs.shape)

    # Eval sitting (true label index = 0)
    sit_correct, sit_total = evaluate_split(
        SITTING_TEST, dict_data, class_HVs, true_label_index=0
    )

    # Eval standing (true label index = 1)
    stand_correct, stand_total = evaluate_split(
        STANDING_TEST, dict_data, class_HVs, true_label_index=1
    )

    print("\n===========================")
    print("  FINAL ACCURACY RESULTS")
    print("===========================")

    total_correct = sit_correct + stand_correct
    total_total   = sit_total + stand_total

    if sit_total > 0:
        print(f"Sitting accuracy : {sit_correct}/{sit_total}  = {sit_correct/sit_total:.3f}")
    else:
        print("Sitting accuracy : no sitting test samples")

    if stand_total > 0:
        print(f"Standing accuracy: {stand_correct}/{stand_total} = {stand_correct/stand_total:.3f}")
    else:
        print("Standing accuracy: no standing test samples")

    if total_total > 0:
        print("----------------------------------")
        print(f"OVERALL accuracy : {total_correct}/{total_total} = {total_correct/total_total:.3f}")
    print("===========================\n")


if __name__ == "__main__":
    main()
