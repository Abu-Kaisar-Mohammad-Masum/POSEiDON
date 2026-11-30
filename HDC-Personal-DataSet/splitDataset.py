import numpy as np
from pathlib import Path

# UPDATE THESE:
SITTING = Path(r"C:\Users\C00478780\Desktop\PoseClassification\HDC-Personal-DataSet\sitting_keypoints_stride5.npz")
STANDING = Path(r"C:\Users\C00478780\Desktop\PoseClassification\HDC-Personal-DataSet\standing_keypoints_stride5.npz")

OUT_DIR = SITTING.parent   # same folder
TRAIN_RATIO = 0.8          # 80% train, 20% test
SEED = 42

rng = np.random.default_rng(SEED)

def split_npz(npz_path: Path, label_name: str):
    data = np.load(npz_path)
    poses = data["poses"]
    N = poses.shape[0]

    idx = np.arange(N)
    rng.shuffle(idx)

    split_point = int(N * TRAIN_RATIO)
    
    train_idx = idx[:split_point]
    test_idx  = idx[split_point:]

    train_poses = poses[train_idx]
    test_poses  = poses[test_idx]

    # save
    np.savez_compressed(
        OUT_DIR / f"{label_name}_train.npz",
        poses=train_poses
    )
    np.savez_compressed(
        OUT_DIR / f"{label_name}_test.npz",
        poses=test_poses
    )

    print(f"{label_name}: {N} → {len(train_idx)} train, {len(test_idx)} test")

def main():
    split_npz(SITTING, "sitting")
    split_npz(STANDING, "standing")

if __name__ == "__main__":
    main()

