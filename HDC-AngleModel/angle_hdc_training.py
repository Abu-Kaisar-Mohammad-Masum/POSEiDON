"""
hdc_angle_train.py

Train and evaluate a simple HDC classifier for
sitting vs standing using joint-angle hypervectors.

Pipeline:
  1. Load extracted_angles.csv
  2. Encode each frame -> 4096-D pose HV
  3. Balance classes (equal samples per label)
  4. Stratified train/validation split
  5. Build class hypervectors (bundling + sign)
  6. Evaluate on validation set with cosine similarity
  7. Save dictionary + class hypervectors for later (Android, etc.)
"""

import os
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
import json

from angle_hdc_encoder import encode_pose_from_row
from angle_hdc_dict import hdc_angle_dict, save_hdc_angle_dict_npz


# -----------------------------
# Hardcoded paths / settings
# -----------------------------

CSV_PATH = r"C:\Users\C00478780\Desktop\PoseClassification\HDC-AngleModel\4extracted_angles.csv"
VAL_FRACTION = 0.2   # 20% validation per class
RANDOM_SEED = 123

# Where to save dictionary + class vectors
MODEL_DIR = r"C:\Users\C00478780\Desktop\PoseClassification\HDC-AngleModel\4angle_class_model"


# -----------------------------
# Utility functions
# -----------------------------

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1D vectors."""
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    dot = float(np.dot(a, b))
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def build_class_hypervectors(
    X_train: np.ndarray,
    y_train: List[str],
    labels: List[str],
) -> Dict[str, np.ndarray]:
    """
    Build one class hypervector per label by bundling + sign.

    X_train: shape (N, D) bipolar ±1
    y_train: length N, string labels
    labels: unique labels (e.g., ["sitting", "standing"])
    """
    D = X_train.shape[1]
    class_hvs: Dict[str, np.ndarray] = {}

    for label in labels:
        indices = [i for i, y in enumerate(y_train) if y == label]
        if not indices:
            raise ValueError(f"No training samples for label '{label}'")

        acc = np.zeros(D, dtype=np.int32)
        for i in indices:
            acc += X_train[i].astype(np.int32)

        hv = np.where(acc >= 0, 1, -1).astype(np.int8)
        class_hvs[label] = hv

    return class_hvs


def evaluate_classifier(
    X_val: np.ndarray,
    y_val: List[str],
    class_hvs: Dict[str, np.ndarray],
) -> Tuple[float, Dict[Tuple[str, str], int]]:
    """
    Evaluate using cosine similarity against class hypervectors.

    Returns:
      - accuracy
      - confusion counts: dict[(true_label, pred_label)] -> count
    """
    confusion: Dict[Tuple[str, str], int] = {}

    correct = 0
    total = len(y_val)

    for x, y_true in zip(X_val, y_val):
        sims = {label: cosine_similarity(x, hv) for label, hv in class_hvs.items()}
        y_pred = max(sims.items(), key=lambda kv: kv[1])[0]

        confusion[(y_true, y_pred)] = confusion.get((y_true, y_pred), 0) + 1

        if y_true == y_pred:
            correct += 1

    acc = correct / total if total > 0 else 0.0
    return acc, confusion


# -----------------------------
# Trainer class
# -----------------------------

class HdcAngleTrainer:
    def __init__(
        self,
        csv_path: str = CSV_PATH,
        val_fraction: float = VAL_FRACTION,
        random_seed: int = RANDOM_SEED,
    ):
        self.csv_path = csv_path
        self.val_fraction = val_fraction
        self.random_seed = random_seed

        self.df: pd.DataFrame = pd.DataFrame()
        self.labels: List[str] = []
        D = hdc_angle_dict["dimension"]
        self.X_train: np.ndarray = np.empty((0, D), dtype=np.int8)
        self.y_train: List[str] = []
        self.X_val: np.ndarray = np.empty((0, D), dtype=np.int8)
        self.y_val: List[str] = []

        self.class_hvs: Dict[str, np.ndarray] = {}

    # --------- Data loading & encoding ---------

    def load_data(self):
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"CSV file not found: {self.csv_path}")

        self.df = pd.read_csv(self.csv_path)
        if "label" not in self.df.columns:
            raise ValueError("CSV must contain a 'label' column.")

        print(f"[INFO] Loaded {len(self.df)} rows from {self.csv_path}")

    def encode_all_poses(self) -> Tuple[np.ndarray, List[str]]:
        """
        Encode each row into a hypervector using the encoder.

        Returns:
          X: shape (N, D) bipolar ±1
          y: length N, string labels
        """
        D = hdc_angle_dict["dimension"]
        N = len(self.df)
        X = np.zeros((N, D), dtype=np.int8)
        y: List[str] = []

        kept_indices = []

        for idx, row in self.df.iterrows():
            hv = encode_pose_from_row(row)  # shape (D,)

            # Optional: drop rows where encoding is all zeros (no valid joints)
            if not np.any(hv != 0):
                continue

            X[len(kept_indices)] = hv
            y.append(str(row["label"]))
            kept_indices.append(idx)

        X = X[:len(kept_indices)]

        print(f"[INFO] Encoded {len(X)} valid poses (out of {len(self.df)})")
        return X, y

    # --------- Balancing & splitting ---------

    def balance_and_split(self, X: np.ndarray, y: List[str]):
        """
        Balance classes and perform a stratified train/validation split.

        - Balances by taking min class size across labels.
        - For each class, splits into train/val according to self.val_fraction.
        """
        rng = np.random.default_rng(self.random_seed)

        label_to_indices: Dict[str, List[int]] = {}
        for i, label in enumerate(y):
            label_to_indices.setdefault(label, []).append(i)

        class_sizes = {label: len(idxs) for label, idxs in label_to_indices.items()}
        print("[INFO] Class sizes before balancing:", class_sizes)

        min_size = min(class_sizes.values())
        print(f"[INFO] Balancing to {min_size} samples per class")

        X_train_list = []
        y_train_list: List[str] = []
        X_val_list = []
        y_val_list: List[str] = []

        for label, indices in label_to_indices.items():
            indices = np.array(indices)
            rng.shuffle(indices)

            indices = indices[:min_size]

            n_val = int(self.val_fraction * min_size)
            if n_val < 1:
                n_val = 1

            val_idx = indices[:n_val]
            train_idx = indices[n_val:]

            X_train_list.append(X[train_idx])
            y_train_list.extend([label] * len(train_idx))

            X_val_list.append(X[val_idx])
            y_val_list.extend([label] * len(val_idx))

        self.X_train = np.vstack(X_train_list)
        self.y_train = y_train_list
        self.X_val = np.vstack(X_val_list)
        self.y_val = y_val_list

        self._shuffle_split_sets(rng)
        self.labels = sorted(label_to_indices.keys())

        print(f"[INFO] Balanced train size: {len(self.X_train)}")
        print(f"[INFO] Balanced val size:   {len(self.X_val)}")

    def _shuffle_split_sets(self, rng: np.random.Generator):
        perm_train = rng.permutation(len(self.X_train))
        self.X_train = self.X_train[perm_train]
        self.y_train = [self.y_train[i] for i in perm_train]

        perm_val = rng.permutation(len(self.X_val))
        self.X_val = self.X_val[perm_val]
        self.y_val = [self.y_val[i] for i in perm_val]

    # --------- Training & evaluation ---------

    def train(self):
        if self.X_train.size == 0:
            raise RuntimeError("Training set is empty. Run balance_and_split() first.")

        self.class_hvs = build_class_hypervectors(self.X_train, self.y_train, self.labels)
        print("[INFO] Trained class hypervectors for labels:", self.labels)

    def evaluate(self):
        if not self.class_hvs:
            raise RuntimeError("Class hypervectors not trained. Run train() first.")
        if self.X_val.size == 0:
            raise RuntimeError("Validation set is empty.")

        acc, confusion = evaluate_classifier(self.X_val, self.y_val, self.class_hvs)
        print(f"[RESULT] Validation accuracy: {acc * 100:.2f}%")

        print("[RESULT] Confusion counts (true, pred):")
        for (y_true, y_pred), count in confusion.items():
            print(f"  {y_true:>10} -> {y_pred:<10}: {count}")

        return acc, confusion


# -----------------------------
# Main entry
# -----------------------------

if __name__ == "__main__":
    trainer = HdcAngleTrainer(
        csv_path=CSV_PATH,
        val_fraction=VAL_FRACTION,
        random_seed=RANDOM_SEED,
    )

    # 1. Load data
    trainer.load_data()

    # 2. Encode all poses into hypervectors
    X, y = trainer.encode_all_poses()

    # 3. Balance classes and split into train/val
    trainer.balance_and_split(X, y)

    # 4. Train class hypervectors
    trainer.train()

    # 5. Evaluate on validation set
    trainer.evaluate()

    # 6. Save dictionary + class hypervectors for Android use
    os.makedirs(MODEL_DIR, exist_ok=True)

    # 6.1 Save FULL dictionary as JSON (symbols + angle_bins)
    angle_dict_json = {
        "dimension": int(hdc_angle_dict["dimension"]),
        "angle_bin_size_deg": float(hdc_angle_dict["angle_bin_size_deg"]),
        "symbols": {},
        "angle_bins": {},
    }

    # Convert symbol HVs
    for name, hv in hdc_angle_dict["symbols"].items():
        angle_dict_json["symbols"][name] = hv.astype(int).tolist()

    # Convert angle bin HVs (0..17)
    for b, hv in hdc_angle_dict["angle_bins"].items():
        angle_dict_json["angle_bins"][str(b)] = hv.astype(int).tolist()


    angle_dict_json_path = os.path.join(MODEL_DIR, "angle_dict.json")
    with open(angle_dict_json_path, "w") as f:
        json.dump(angle_dict_json, f)
    print(f"[SAVE] Angle dictionary JSON saved to {angle_dict_json_path}")

    # Optional: also save NPZ for debugging / Python-side reuse
    npz_path = os.path.join(MODEL_DIR, "angle_dict.npz")
    save_hdc_angle_dict_npz(hdc_angle_dict, npz_path)
    print(f"[SAVE] Angle dictionary NPZ saved to {npz_path}")

    # 6.2 Save CLASS vectors as JSON
    class_hvs_json = {
        label: hv.astype(int).tolist()
        for label, hv in trainer.class_hvs.items()
    }

    class_hvs_path = os.path.join(MODEL_DIR, "class_hvs.json")
    with open(class_hvs_path, "w") as f:
        json.dump(class_hvs_json, f)
    print(f"[SAVE] Class hypervectors JSON saved to {class_hvs_path}")
