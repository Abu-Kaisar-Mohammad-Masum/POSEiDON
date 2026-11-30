import os, re, random, shutil, csv
from pathlib import Path

# ====== CONFIGURE THESE TWO PATHS ======
SRC_DIR = r"C:\Users\C00478780\Desktop\Stanford40\JPEGImages"
OUT_DIR = r"C:\Users\C00478780\Desktop\MediaPipe-PoseClassification"
# ======================================

SEED = 1337
TRAIN_RATIO = 0.8
CLASSES = ["applauding", "drinking"]

random.seed(SEED)
src = Path(SRC_DIR)
out = Path(OUT_DIR)

patt = {c: re.compile(rf"^{c}[_\-].*\.(jpg|jpeg|png)$", re.IGNORECASE) for c in CLASSES}

# Collect files
found = {c: [] for c in CLASSES}
for p in src.glob("*"):
    if not p.is_file():
        continue
    name = p.name
    for c, rx in patt.items():
        if rx.match(name):
            found[c].append(p)
            break

# Report
for c in CLASSES:
    print(f"{c}: {len(found[c])} images found")

# Make dirs
for c in CLASSES:
    for split in ["train", "val"]:
        (out / c / split).mkdir(parents=True, exist_ok=True)

# Split & copy
manifest_rows = [("relative_path", "label", "split")]
for c in CLASSES:
    imgs = found[c]
    random.shuffle(imgs)
    n_train = int(len(imgs) * TRAIN_RATIO)
    train_imgs = imgs[:n_train]
    val_imgs = imgs[n_train:]

    for split, group in [("train", train_imgs), ("val", val_imgs)]:
        for src_path in group:
            dst_path = out / c / split / src_path.name
            shutil.copy2(src_path, dst_path)
            rel = dst_path.relative_to(out).as_posix()
            manifest_rows.append((rel, c, split))

# Write manifest
with open(out / "manifest.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerows(manifest_rows)

print(f"\nDone. Output at: {out}")
for c in CLASSES:
    tr = len(list((out / c / 'train').glob('*')))
    va = len(list((out / c / 'val').glob('*')))
    print(f"  {c}: train={tr}, val={va}")
print(f"Manifest: {out/'manifest.csv'}")
