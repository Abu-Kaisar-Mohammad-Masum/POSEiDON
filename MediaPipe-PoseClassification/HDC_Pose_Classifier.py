# HDC_Pose_Classifier.py (verbose, fixed)
import csv, json
from pathlib import Path
import numpy as np
import sys, time, traceback
np.seterr(all="raise")  # throw on NaN/Inf so we see where it happens

# ===== CONFIG: update to your split folder =====
DATA_ROOT = r"C:\Users\C00478780\Desktop\MediaPipe-PoseClassification"
TRAIN_CSV = Path(DATA_ROOT) / "features_train.csv"
VAL_CSV   = Path(DATA_ROOT) / "features_val.csv"

D = 1024
N_JOINTS = 33
FEATS_PER_JOINT = 4
SEED = 42

# Focus on upper body (helpful for applauding/drinking)
UPPER_BODY_JOINTS = [0, 9, 10, 11, 12, 13, 14, 15, 16]  # nose, mouth L/R, shoulders, elbows, wrists
USE_UPPER_BODY_ONLY = True
JOINT_INDEX_LIST = UPPER_BODY_JOINTS if USE_UPPER_BODY_ONLY else list(range(33))

# Missing joint token
MISSING_WEIGHT = 0.25  # set 0.0 to disable

OUT_NPZ  = Path(DATA_ROOT) / "hdc_pose_model_1024.npz"
OUT_META = Path(DATA_ROOT) / "hdc_pose_model_meta.json"

rng = np.random.default_rng(SEED)
np.seterr(all="raise")  # fail fast on NaN/Inf

def sign_bip(x): return np.where(x >= 0, 1.0, -1.0)
MISSING_HV = sign_bip(rng.standard_normal((D,)))  # special token for missing joints

def cosine(a,b):
    na=np.linalg.norm(a); nb=np.linalg.norm(b)
    return 0.0 if na==0 or nb==0 else float(np.dot(a,b)/(na*nb))

def read_rows(path: Path):
    if not path.exists():
        print(f"Missing CSV: {path}")
        return []
    rows=[]
    with open(path,"r",newline="") as f:
        r=csv.reader(f)
        header=next(r, None)
        for row in r: rows.append(row)
    return rows

def row_to_feats(row, start=2):
    # Expect: [split, label, f0..fN] with N = 33 * 4
    vals=[]
    for k in range(N_JOINTS*FEATS_PER_JOINT):
        try:
            v=float(row[start+k])
            if not np.isfinite(v): v=0.0
        except:
            v=0.0
        vals.append(v)
    return np.array(vals, dtype=np.float32).reshape(N_JOINTS, FEATS_PER_JOINT)

def make_item_memory(n, D, rng): return sign_bip(rng.standard_normal((n,D)))
def make_projection(D, F, rng):  return sign_bip(rng.standard_normal((D,F)))

def encode_pose_hv(joint_feats, joint_IM, proj_W):
    """
    Returns:
      hv   : (D,) bipolar pose hypervector
      used : number of joints that contributed (non-missing)
    """
    acc = np.zeros((D,), dtype=np.float32)
    used = 0
    for j in JOINT_INDEX_LIST:
        f = joint_feats[j]  # (x,y,z,mask)
        visible = not (abs(f[3]) < 1e-6 and np.all(np.abs(f[:3]) < 1e-6))
        if visible:
            pos_hv = sign_bip(proj_W @ f)   # (D,)
            acc += (joint_IM[j] * pos_hv)   # bind + bundle
            used += 1
        else:
            if MISSING_WEIGHT > 0.0:
                acc += MISSING_WEIGHT * (joint_IM[j] * MISSING_HV)
    return sign_bip(acc), used

def train_HVs(rows, label_to_idx, joint_IM, W):
    C=len(label_to_idx)
    sums=np.zeros((C,D), dtype=np.float32)
    counts=np.zeros((C,), dtype=np.int32)
    used_joints=0; total_samples=0

    t0 = time.time()
    for idx, row in enumerate(rows):
        try:
            feats = row_to_feats(row)
            hv, used = encode_pose_hv(feats, joint_IM, W)

            # skip only if literally nothing contributed AND missing token disabled
            if used==0 and MISSING_WEIGHT==0.0:
                continue

            c = label_to_idx[row[1]]
            sums[c] += hv
            counts[c] += 1
            used_joints += used
            total_samples += 1

            if (idx+1) % 25 == 0:
                print(f"  trained {idx+1}/{len(rows)} rows...", flush=True)

        except Exception as e:
            print(f"\n Exception at train row {idx}", flush=True)
            print("Row head:", row[:8], flush=True)
            traceback.print_exc()
            sys.exit(1)

    print(f"Train loop done in {time.time()-t0:.2f}s", flush=True)
    class_HVs = sign_bip(sums)
    return class_HVs, counts, used_joints, total_samples

def eval_HVs(rows, label_to_idx, class_HVs, joint_IM, W):
    C=len(label_to_idx)
    conf=np.zeros((C,C), dtype=np.int32)
    correct=0; total=0; skipped=0
    for row in rows:
        feats = row_to_feats(row)
        hv, used = encode_pose_hv(feats, joint_IM, W)
        if used==0 and MISSING_WEIGHT == 0.0:
            skipped+=1
            continue
        sims=[cosine(hv, class_HVs[c]) for c in range(C)]
        pred=int(np.argmax(sims))
        true=label_to_idx[row[1]]
        conf[true,pred]+=1
        correct += int(pred==true)
        total+=1
    acc = (correct / total) if total>0 else 0.0
    return acc, conf, total, skipped

def main():
    train_rows = read_rows(TRAIN_CSV)
    val_rows   = read_rows(VAL_CSV)

    print(f"TRAIN rows: {len(train_rows)}")
    print(f"VAL   rows: {len(val_rows)}")

    if not train_rows:
        print("No training rows found. Check DATA_ROOT or regenerate features.")
        return

    labels = sorted(list({row[1] for row in train_rows}))
    label_to_idx = {lbl:i for i,lbl in enumerate(labels)}
    print("Labels:", labels)

    # Build memories
    print("Building item memories / projection...", flush=True)
    joint_IM = make_item_memory(N_JOINTS, D, rng)
    W = make_projection(D, FEATS_PER_JOINT, rng)

    print("Training class HVs...", flush=True)
    try:
        class_HVs, counts, used_joints, total_used = train_HVs(train_rows, label_to_idx, joint_IM, W)
    except Exception:
        print("\nAborted during training due to the above error.", flush=True)
    sys.exit(1)

    print("Train sample counts per label:", {lbl:int(counts[i]) for lbl,i in label_to_idx.items()})
    if total_used > 0:
        print(f"Avg used joints per used sample: {(used_joints/max(1,total_used)):.1f} / {len(JOINT_INDEX_LIST)}")

    if counts.sum()==0:
        print("All training samples unusable (no joints or all skipped). "
              "Consider lowering VIS_THR in extraction or setting MISSING_WEIGHT>0.")
        return

    # Evaluate on train
    acc_tr, conf_tr, ntr, skip_tr = eval_HVs(train_rows, label_to_idx, class_HVs, joint_IM, W)
    print(f"\nTRAIN acc={acc_tr:.3f}  n_used={ntr}  skipped={skip_tr}")
    print(conf_tr)

    # Evaluate on val
    if not val_rows:
        print("\n No validation rows found; skipping VAL.")
    else:
        acc_va, conf_va, nva, skip_va = eval_HVs(val_rows, label_to_idx, class_HVs, joint_IM, W)
        print(f"\nVAL   acc={acc_va:.3f}  n_used={nva}  skipped={skip_va}")
        print(conf_va)

    # Save model
    np.savez_compressed(OUT_NPZ, D=np.array([D]), labels=np.array(labels),
                        joint_IM=joint_IM, proj_W=W, class_HVs=class_HVs)
    with open(OUT_META,"w") as f:
        json.dump({
            "D":D,"labels":labels,"seed":SEED,"feats_per_joint":FEATS_PER_JOINT,
            "scheme":"poseHV = sign(sum_j jointIM[j] * sign(W @ feats_j))",
            "joints_used": ("upper" if USE_UPPER_BODY_ONLY else "all"),
            "missing_weight": MISSING_WEIGHT
        }, f, indent=2)
    print(f"\nSaved:\n  {OUT_NPZ}\n  {OUT_META}")

if __name__ == "__main__":
    main()
