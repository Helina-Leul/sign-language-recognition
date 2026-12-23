import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from extract_keypoints import extract_clip, make_detector, VIDEO_DIR
from train_rf import KP_NPZ, ROOT, SPLIT_CSV, clip_features

MODEL_PATH = ROOT / "models" / "rf_baseline.joblib"
NO_SIGN = "No clear sign"


def load_model():
    clf = joblib.load(MODEL_PATH)["model"]
    df = pd.read_csv(SPLIT_CSV)
    names = dict(zip(df["sign_id"], df["sign_name"]))
    labels = [f"{int(i)} {names[int(i)]}" for i in clf.classes_]
    return clf, labels


def predict_points(clf, labels, pts, mask, conf_min=0.50):
    """One clip -> word, confidence, top 3 (word, prob)."""
    x = clip_features(pts, mask)[None, :]
    probs = clf.predict_proba(x)[0]
    order = np.argsort(probs)[::-1]
    top = [(labels[i], float(probs[i])) for i in order[:3]]
    word = top[0][0] if top[0][1] >= conf_min else NO_SIGN
    return word, top[0][1], top


def valcheck():
    """Pick conf_min using val only."""
    kp = np.load(KP_NPZ)
    names = [str(n) for n in kp["names"]]
    idx = {n: i for i, n in enumerate(names)}
    df = pd.read_csv(SPLIT_CSV)
    df["name"] = df["file"].map(lambda p: Path(p).stem)
    df = df[df["split"] == "val"].reset_index(drop=True)
    clf, labels = load_model()
    X = np.stack([clip_features(kp["points"][idx[n]], kp["mask"][idx[n]])
                  for n in df["name"]])
    probs = clf.predict_proba(X)
    conf = probs.max(axis=1)
    pred_id = clf.classes_[probs.argmax(axis=1)]
    true_id = df["sign_id"].to_numpy()
    print(f"Val clips: {len(df)}")
    print("conf_min  kept%  acc(kept)  acc(all)")
    for t in (0.30, 0.40, 0.50, 0.60, 0.70, 0.80):
        keep = conf >= t
        acc_all = (pred_id == true_id).mean()
        acc_keep = (pred_id[keep] == true_id[keep]).mean() if keep.any() else 0.0
        print(f"{t:8.2f}  {keep.mean() * 100:5.1f}  {acc_keep:9.3f}  {acc_all:8.3f}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python src\\predict.py valcheck")
        print("   or: python src\\predict.py data\\raw\\all\\024_009_001.mp4")
        return
    arg = sys.argv[1]
    if arg == "valcheck":
        valcheck()
        return
    clf, labels = load_model()
    detector = make_detector()
    t0 = time.time()
    pts, mask, s = extract_clip(detector, Path(arg))
    word, conf, top = predict_points(clf, labels, pts, mask)
    dt = time.time() - t0
    print(f"File: {Path(arg).name}")
    print(f"Hands: any {s['any']}/{s['kept']} frames, two hands {s['both']}")
    print(f"Word: {word}  (confidence {conf:.2f})")
    print("Top 3: " + ", ".join(f"{w} {p:.2f}" for w, p in top))
    print(f"Total time: {dt:.2f}s (video decode + landmarks + model)")


if __name__ == "__main__":
    main()
