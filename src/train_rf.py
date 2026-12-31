import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

ROOT = Path(__file__).resolve().parent.parent
KP_NPZ = ROOT / "data" / "keypoints.npz"
SPLIT_CSV = ROOT / "data" / "split.csv"
MODEL_OUT = ROOT / "models" / "rf_baseline.joblib"
DROP_SIGNS = {40}          # Patience: hand found in only 28% of frames
N_LM = 21
COORD_NAMES = [f"p{i}_{a}" for i in range(N_LM) for a in ("x", "y")]


def clip_features(pts, mask):
    """pts (30,2,21,3), mask (30,2) -> 506 numbers."""
    feats = []
    for s in range(2):
        m = mask[:, s].astype(bool)             # (30,)
        out = np.zeros((len(m), N_LM * 2), dtype=np.float32)
        for t in range(len(m)):
            if not m[t]:
                continue
            v = pts[t, s, :, :2] - pts[t, s, 0, :2]     # wrist to (0,0)
            size = np.linalg.norm(v[12])                # wrist -> middle tip
            if size < 1e-6:
                continue
            out[t] = (v / size).reshape(-1)
        present = out[m]                        # (K, 42)
        feats.append(np.array([m.mean()], dtype=np.float32))
        if len(present) == 0:
            feats.append(np.zeros(N_LM * 2 * 4, dtype=np.float32))
            feats.append(np.zeros(N_LM * 2 * 2, dtype=np.float32))
            continue
        feats.append(np.concatenate([
            present.mean(0), present.std(0), present.min(0), present.max(0)
        ]))
        pairs = [t for t in range(1, len(m)) if m[t] and m[t - 1]]
        if pairs:
            d = np.stack([out[t] - out[t - 1] for t in pairs])
            feats.append(np.concatenate([d.mean(0), d.std(0)]))
        else:
            feats.append(np.zeros(N_LM * 2 * 2, dtype=np.float32))
    return np.concatenate(feats)


def main():
    kp = np.load(KP_NPZ)
    names = [str(n) for n in kp["names"]]
    points, mask = kp["points"], kp["mask"]
    idx = {n: i for i, n in enumerate(names)}

    df = pd.read_csv(SPLIT_CSV)
    df["name"] = df["file"].map(lambda p: Path(str(p).replace("\\", "/")).stem)
    df = df[~df["sign_id"].isin(DROP_SIGNS)].reset_index(drop=True)
    rows = [idx[n] for n in df["name"]]

    t0 = time.time()
    X = np.stack([clip_features(points[i], mask[i]) for i in rows])
    y = df["sign_id"].to_numpy()
    split = df["split"].to_numpy()
    print(f"Features: {X.shape} | clips: {len(y)} | words: {len(set(y))} "
          f"| {time.time() - t0:.1f}s")

    tr, va, te = split == "train", split == "val", split == "test"
    clf = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)
    t0 = time.time()
    clf.fit(X[tr], y[tr])
    print(f"Fit time: {time.time() - t0:.1f}s")

    for nm, m in (("train", tr), ("val", va), ("test", te)):
        acc = accuracy_score(y[m], clf.predict(X[m]))
        print(f"{nm:5s}: {acc:.3f} ({int(m.sum())} clips)")

    pred = clf.predict(X[te])
    p, r, f1, _ = precision_recall_fscore_support(
        y[te], pred, average="macro", zero_division=0
    )
    print(f"Test macro: precision {p:.3f}, recall {r:.3f}, F1 {f1:.3f}")

    labels = sorted(set(y))
    names_by_id = dict(zip(df["sign_id"], df["sign_name"]))
    target = [f"{i} {names_by_id[i]}" for i in labels]
    print("\nPer-word test report:")
    print(classification_report(y[te], pred, labels=labels,
                                target_names=target, zero_division=0))
    print("Confusion matrix (rows = true, cols = predicted):")
    cm = confusion_matrix(y[te], pred, labels=labels)
    print("      " + " ".join(f"{i:>4d}" for i in labels))
    for i, row in zip(labels, cm):
        print(f"{i:>4d}  " + " ".join(f"{v:>4d}" for v in row))

    t0 = time.time()
    for i in range(int(te.sum())):
        clf.predict(X[te][i:i + 1])
    ms = (time.time() - t0) / int(te.sum()) * 1000
    print(f"\nPrediction time: {ms:.2f} ms per clip")

    MODEL_OUT.parent.mkdir(exist_ok=True)
    joblib.dump({"model": clf, "feature_names": None}, MODEL_OUT)
    print("Saved", MODEL_OUT)


if __name__ == "__main__":
    main()
