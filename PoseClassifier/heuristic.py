"""
heuristic_pose_classifier_eval.py

Evaluate a simple rule-based (heuristic) pose classifier on the same
4extracted_angles.csv data used for HDC.

Assumes the CSV has:
    - a 'label' column with values like:
        'sitting', 'standing', 'reaching', 'squating'
    - 8 joint-angle columns (in degrees) as defined in ANGLE_COLS below.

You will likely need to tweak:
  - CSV_PATH
  - ANGLE_COLS names to match your actual CSV
  - threshold values inside `heuristic_predict`
"""

import pandas as pd
import numpy as np
from collections import defaultdict, Counter
from typing import Dict, List, Tuple

# ------------------------------------------------------------------
# CONFIG: paths + column names  (ADJUST THESE TO MATCH YOUR CSV)
# ------------------------------------------------------------------

CSV_PATH = r"C:\Users\C00478780\Desktop\PoseClassification\PoseClassifier\4extracted_angles.csv"

LABEL_COL = "label"

# These are example column names; change to your actual CSV column names.
ANGLE_COLS = {
    "left_shoulder":  "left_shoulder_angle",
    "right_shoulder": "right_shoulder_angle",
    "left_elbow":     "left_elbow_angle",
    "right_elbow":    "right_elbow_angle",
    "left_hip":       "left_hip_angle",
    "right_hip":      "right_hip_angle",
    "left_knee":      "left_knee_angle",
    "right_knee":     "right_knee_angle",
}



# ------------------------------------------------------------------
# Heuristic classifier
# ------------------------------------------------------------------

def heuristic_predict(row: pd.Series) -> str:
    """
    Very simple rule-based classifier using 8 joint angles.

    Returns one of:
        'sitting', 'standing', 'reaching', 'squating'
    (spelling 'squating' matches your dataset)

    You *will* likely want to tune these thresholds.
    """

    # Extract angles (in degrees). If any are missing, return 'unknown'.
    try:
        ls = float(row[ANGLE_COLS["left_shoulder"]])
        rs = float(row[ANGLE_COLS["right_shoulder"]])
        le = float(row[ANGLE_COLS["left_elbow"]])
        re = float(row[ANGLE_COLS["right_elbow"]])
        lh = float(row[ANGLE_COLS["left_hip"]])
        rh = float(row[ANGLE_COLS["right_hip"]])
        lk = float(row[ANGLE_COLS["left_knee"]])
        rk = float(row[ANGLE_COLS["right_knee"]])
    except KeyError as e:
        raise KeyError(f"Missing angle column in CSV: {e}") from e

    # Basic angle aggregates
    knee_min = min(lk, rk)
    knee_avg = 0.5 * (lk + rk)
    hip_min = min(lh, rh)
    hip_avg = 0.5 * (lh + rh)
    shoulder_min = min(ls, rs)
    shoulder_avg = 0.5 * (ls + rs)
    elbow_min = min(le, re)
    elbow_avg = 0.5 * (le + re)

    # -------- Heuristic rules (you can adjust these) --------
    # Standing: legs mostly straight, hips straight, arms relaxed
    if (
        knee_min >= 165.0 and
        hip_min >= 165.0 and
        shoulder_avg >= 140.0 and
        elbow_avg >= 150.0
    ):
        return "standing"

    # Squatting: knees strongly bent
    if knee_avg < 130.0 and hip_avg < 160.0:
        return "squating"   # use your dataset's spelling

    # Sitting: knees bent but torso still somewhat upright
    if knee_avg < 150.0 and hip_avg < 175.0:
        return "sitting"

    # Reaching: arms raised / extended while legs are mostly straight
    if (
        knee_min >= 150.0 and
        hip_min >= 160.0 and
        (shoulder_min < 130.0 or elbow_min < 140.0)
    ):
        return "reaching"

    # Fallback: if nothing matched, guess standing (common neutral class)
    return "standing"


# ------------------------------------------------------------------
# Metrics computation
# ------------------------------------------------------------------

def compute_confusion_and_metrics(
    y_true: List[str],
    y_pred: List[str],
) -> None:
    """
    Print confusion matrix + per-class precision/recall/F1 + accuracy.
    """
    assert len(y_true) == len(y_pred)
    n = len(y_true)
    labels = sorted(set(y_true) | set(y_pred))

    # Confusion counts: (true, pred) -> count
    conf: Dict[Tuple[str, str], int] = defaultdict(int)
    for t, p in zip(y_true, y_pred):
        conf[(t, p)] += 1

    # Print confusion matrix
    print("\n================ CONFUSION MATRIX ================")
    print("rows = true, cols = predicted\n")

    # header
    header = ["true\\pred"] + labels
    print("{:>12}".format(header[0]), end="")
    for lbl in labels:
        print("{:>12}".format(lbl), end="")
    print()

    # rows
    for t in labels:
        print("{:>12}".format(t), end="")
        for p in labels:
            print("{:>12}".format(conf.get((t, p), 0)), end="")
        print()
    print("==================================================\n")

    # Per-class metrics
    print("Per-class metrics:")
    print("{:<12}{:>10}{:>10}{:>10}{:>10}".format(
        "Class", "Precision", "Recall", "F1", "Support"
    ))

    total_correct = 0
    total = n

    macro_precisions = []
    macro_recalls = []
    macro_f1s = []

    for c in labels:
        tp = conf.get((c, c), 0)
        fp = sum(conf.get((t, c), 0) for t in labels if t != c)
        fn = sum(conf.get((c, p), 0) for p in labels if p != c)
        support = sum(conf.get((c, p), 0) for p in labels)

        total_correct += tp

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0.0)

        macro_precisions.append(precision)
        macro_recalls.append(recall)
        macro_f1s.append(f1)

        print("{:<12}{:>10.3f}{:>10.3f}{:>10.3f}{:>10d}".format(
            c, precision, recall, f1, support
        ))

    accuracy = total_correct / total if total > 0 else 0.0
    macro_precision = float(np.mean(macro_precisions)) if macro_precisions else 0.0
    macro_recall = float(np.mean(macro_recalls)) if macro_recalls else 0.0
    macro_f1 = float(np.mean(macro_f1s)) if macro_f1s else 0.0

    print("\nOverall accuracy: {:.3f}".format(accuracy))
    print("Macro precision:  {:.3f}".format(macro_precision))
    print("Macro recall:     {:.3f}".format(macro_recall))
    print("Macro F1:         {:.3f}".format(macro_f1))
    print("==================================================\n")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main():
    df = pd.read_csv(CSV_PATH)
    if LABEL_COL not in df.columns:
        raise ValueError(f"CSV must have a '{LABEL_COL}' column.")

    print(f"[INFO] Loaded {len(df)} rows from {CSV_PATH}")
    print("[INFO] Label distribution:", Counter(df[LABEL_COL]))

    y_true: List[str] = []
    y_pred: List[str] = []

    for _, row in df.iterrows():
        true_label = str(row[LABEL_COL])
        pred_label = heuristic_predict(row)

        y_true.append(true_label)
        y_pred.append(pred_label)

    compute_confusion_and_metrics(y_true, y_pred)


if __name__ == "__main__":
    main()
