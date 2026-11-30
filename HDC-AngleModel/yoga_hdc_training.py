"""
yoga_hdc_training.py

Train and evaluate a multi-class HDC classifier for yoga poses
using joint-angle hypervectors.

Pipeline:
  1. Load yoga_angles.csv
  2. Filter out classes with too few samples (e.g., <60)
  3. Encode each row -> 4096-D pose HV
  4. Balance classes to a fixed number of samples per label
  5. Stratified train/validation split (per class)
  6. Build class hypervectors (bundling + sign)
  7. Evaluate on validation set
  8. Save dictionary + class HVs as JSON for Android
"""

import os
import json
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from angle_hdc_encoder import encode_pose_from_row
from angle_hdc_dict import hdc_angle_dict


# -----------------------------
# Hardcoded paths
# -----------------------------
CSV_PATH = r"C:\Users\C00478780\Desktop\PoseClassification\HDC-AngleModel\train_yoga_angles.csv"
VAL_FRACTION = 0.2
RANDOM_SEED = 123

MODEL_DIR = r"C:\Users\C00478780\Desktop\PoseClassification\HDC-AngleModel\yoga_hdc_model"


# -----------------------------
# Utils
# -----------------------------

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    dot = float(np.dot(a, b))
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def build_class_hypervectors(X_train, y_train, labels):
    D = X_train.shape[1]
    class_hvs = {}

    for label in labels:
        idx = [i for i, y in enumerate(y_train) if y == label]
        acc = np.zeros(D, dtype=np.int32)
        for i in idx:
            acc += X_train[i].astype(np.int32)

        hv = np.where(acc >= 0, 1, -1).astype(np.int8)
        class_hvs[label] = hv

    return class_hvs


def evaluate_classifier(X_val, y_val, class_hvs):
    confusion = {}
    correct = 0

    for x, y_true in zip(X_val, y_val):
        sims = {lbl: cosine_similarity(x, hv) for lbl, hv in class_hvs.items()}
        y_pred = max(sims.items(), key=lambda kv: kv[1])[0]

        confusion[(y_true, y_pred)] = confusion.get((y_true, y_pred), 0) + 1
        correct += int(y_true == y_pred)

    return correct / len(y_val), confusion


def per_class_accuracy(confusion, labels):
    accs = {}
    for lbl in labels:
        tp = confusion.get((lbl, lbl), 0)
        total = sum(cnt for (y_t, _), cnt in confusion.items() if y_t == lbl)
        accs[lbl] = tp / total if total > 0 else 0.0
    return accs


# -----------------------------
# Trainer
# -----------------------------

class YogaHdcTrainer:
    def __init__(self, csv_path=CSV_PATH, val_fraction=VAL_FRACTION, random_seed=RANDOM_SEED):
        self.csv_path = csv_path
        self.val_fraction = val_fraction
        self.random_seed = random_seed

        self.df = pd.DataFrame()
        self.labels = []

        D = hdc_angle_dict["dimension"]
        self.X_train = np.empty((0, D), dtype=np.int8)
        self.y_train = []
        self.X_val = np.empty((0, D), dtype=np.int8)
        self.y_val = []

        self.class_hvs = {}

    # -------------------------
    # Data loading
    # -------------------------

    def load_data(self):
        self.df = pd.read_csv(self.csv_path)
        print(f"[INFO] Loaded {len(self.df)} rows.")
        print("[INFO] Raw classes:", sorted(self.df["label"].unique()))

    def filter_by_min_samples(self, min_count: int):
        vc = self.df["label"].value_counts()
        keep = vc[vc >= min_count].index.tolist()
        print(f"[INFO] Keeping {len(keep)} classes >= {min_count} samples")
        print("[INFO] Removed:", [c for c in vc.index if c not in keep])

        before = len(self.df)
        self.df = self.df[self.df["label"].isin(keep)].reset_index(drop=True)
        after = len(self.df)
        print(f"[INFO] Filtered rows: {before} → {after}")

        self.labels = keep

    # -------------------------
    # Encoding
    # -------------------------

    def encode_all_poses(self):
        D = hdc_angle_dict["dimension"]
        N = len(self.df)

        X = np.zeros((N, D), dtype=np.int8)
        y = []

        k = 0
        for _, row in self.df.iterrows():
            hv = encode_pose_from_row(row)
            if not np.any(hv != 0):
                continue

            X[k] = hv
            y.append(row["label"])
            k += 1

        X = X[:k]
        print(f"[INFO] Encoded {k} valid poses.")
        return X, y

    # -------------------------
    # Balancing
    # -------------------------

    def balance_and_split(self, X, y, target_per_class=90):
        rng = np.random.default_rng(self.random_seed)

        # group
        label_to_idx = {}
        for i, label in enumerate(y):
            label_to_idx.setdefault(label, []).append(i)

        # summarize
        class_sizes = {lbl: len(idxs) for lbl, idxs in label_to_idx.items()}
        print("[INFO] Class sizes after encoding:", class_sizes)

        min_size = min(class_sizes.values())
        if min_size < target_per_class:
            print(f"[WARN] Reducing target per-class to {min_size}")
            target_per_class = min_size

        print(f"[INFO] Using {target_per_class} samples/class")

        X_train_list = []
        X_val_list = []
        y_train_list = []
        y_val_list = []

        for lbl, idxs in label_to_idx.items():
            idxs = np.array(idxs)
            rng.shuffle(idxs)

            idxs = idxs[:target_per_class]
            n_val = max(1, int(self.val_fraction * target_per_class))

            val_idx = idxs[:n_val]
            train_idx = idxs[n_val:]

            X_train_list.append(X[train_idx])
            X_val_list.append(X[val_idx])

            y_train_list.extend([lbl] * len(train_idx))
            y_val_list.extend([lbl] * len(val_idx))

        self.X_train = np.vstack(X_train_list)
        self.X_val = np.vstack(X_val_list)
        self.y_train = y_train_list
        self.y_val = y_val_list

        # shuffle
        perm_tr = rng.permutation(len(self.X_train))
        perm_va = rng.permutation(len(self.X_val))

        self.X_train = self.X_train[perm_tr]
        self.y_train = [self.y_train[i] for i in perm_tr]

        self.X_val = self.X_val[perm_va]
        self.y_val = [self.y_val[i] for i in perm_va]

        print(f"[INFO] Train size: {len(self.X_train)}, Val size: {len(self.X_val)}")

    # -------------------------
    # Train & eval
    # -------------------------

    def train(self):
        self.class_hvs = build_class_hypervectors(self.X_train, self.y_train, self.labels)
        print("[INFO] Trained", len(self.class_hvs), "class hypervectors.")

    def evaluate(self):
        acc, confusion = evaluate_classifier(self.X_val, self.y_val, self.class_hvs)
        print(f"[RESULT] Accuracy: {acc*100:.2f}%")

        per_cls = per_class_accuracy(confusion, self.labels)
        print("\n[RESULT] Per-class accuracy:")
        for lbl in self.labels:
            print(f"{lbl:30s}: {per_cls[lbl]*100:5.1f}%")

        return acc, confusion, per_cls


# -----------------------------
# Saving JSON – updated for angle_vectors
# -----------------------------

def save_model_json(trainer: YogaHdcTrainer):
    os.makedirs(MODEL_DIR, exist_ok=True)

    # 1. Save dictionary (symbols + angle vectors)
    dict_json = {
        "dimension": int(hdc_angle_dict["dimension"]),
        "angle_resolution_deg": 1.0,
        "symbols": {},
        "angle_vectors": {},
    }

    for name, hv in hdc_angle_dict["symbols"].items():
        dict_json["symbols"][name] = hv.astype(int).tolist()

    for deg, hv in hdc_angle_dict["angle_vectors"].items():
        dict_json["angle_vectors"][str(deg)] = hv.astype(int).tolist()

    with open(os.path.join(MODEL_DIR, "angle_dict_yoga.json"), "w") as f:
        json.dump(dict_json, f)

    print("[SAVE] Saved angle dictionary JSON.")

    # 2. Save class hypervectors
    class_json = {lbl: hv.astype(int).tolist() for lbl, hv in trainer.class_hvs.items()}

    with open(os.path.join(MODEL_DIR, "class_hvs_yoga.json"), "w") as f:
        json.dump(class_json, f)

    print("[SAVE] Saved yoga class hypervectors.")


# -----------------------------
# Main
# -----------------------------

if __name__ == "__main__":
    trainer = YogaHdcTrainer()

    trainer.load_data()
    trainer.filter_by_min_samples(min_count=60)

    X, y = trainer.encode_all_poses()
    trainer.balance_and_split(X, y, target_per_class=90)

    trainer.train()
    trainer.evaluate()

    save_model_json(trainer)
