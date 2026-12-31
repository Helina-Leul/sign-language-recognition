import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from extract_keypoints import extract_clip, make_detector, VIDEO_DIR
from train_rf import DROP_SIGNS, KP_NPZ, ROOT, SPLIT_CSV, clip_features
MODEL_PATH = ROOT / "models" / "rf_baseline.joblib"
NO_SIGN = "No clear sign"
MIN_HAND_RATE = 0.10   # minimum part of frames with a hand; chosen on val only


def load_model():
    clf = joblib.load(MODEL_PATH)["model"]
    df = pd.read_csv(SPLIT_CSV)
    names = dict(zip(df["sign_id"], df["sign_name"]))
    labels = [f"{int(i)} {names[int(i)]}" for i in clf.classes_]
    return clf, labels


def predict_points(clf, labels, pts, mask, conf_min=0.50, min_hand_rate=MIN_HAND_RATE):
    """One clip -> word, confidence, top 3 (word, prob).
    Reject the clip if too few frames have a hand, before we accept a word."""
    hand_rate = float(mask.any(axis=1).mean())
    x = clip_features(pts, mask)[None, :]
    probs = clf.predict_proba(x)[0]
    order = np.argsort(probs)[::-1]
    top = [(labels[i], float(probs[i])) for i in order[:3]]
    if hand_rate < min_hand_rate:
        return NO_SIGN, top[0][1], top
    word = top[0][0] if top[0][1] >= conf_min else NO_SIGN
    return word, top[0][1], top


def valcheck():
    """Pick conf_min using val only. Separate the 15 supported words
    from the 5 Patience clips (Patience was not in training)."""
    kp = np.load(KP_NPZ)
    names = [str(n) for n in kp["names"]]
    idx = {n: i for i, n in enumerate(names)}
    df = pd.read_csv(SPLIT_CSV)
    df["name"] = df["file"].map(lambda p: Path(str(p).replace("\\", "/")).stem)
    df = df[df["split"] == "val"].reset_index(drop=True)
    clf, labels = load_model()
    X = np.stack([clip_features(kp["points"][idx[n]], kp["mask"][idx[n]])
                  for n in df["name"]])
    probs = clf.predict_proba(X)
    conf = probs.max(axis=1)
    pred_id = clf.classes_[probs.argmax(axis=1)]
    true_id = df["sign_id"].to_numpy()
    hand = np.array([float(kp["mask"][idx[n]].any(axis=1).mean())
                     for n in df["name"]])
    known = (~df["sign_id"].isin(DROP_SIGNS)).to_numpy()   # 15 supported words
    print(f"Val clips: {len(df)} | supported: {int(known.sum())} | "
          f"Patience (not trained): {int((~known).sum())}")
    print(f"Supported val clips only (hand rule: hand rate >= {MIN_HAND_RATE:.2f}):")
    print("conf_min  kept%  acc(kept)  correct/all")
    tk, pk = true_id[known], pred_id[known]
    ok_hand = hand[known] >= MIN_HAND_RATE
    for t in (0.30, 0.40, 0.50, 0.60, 0.70, 0.80):
        keep = ok_hand & (conf[known] >= t)
        acc_keep = (pk[keep] == tk[keep]).mean() if keep.any() else 0.0
        correct_all = (pk[keep] == tk[keep]).sum() / known.sum()
        print(f"{t:8.2f}  {keep.mean() * 100:5.1f}  {acc_keep:9.3f}  {correct_all:8.3f}")
    accept = (hand >= MIN_HAND_RATE) & (conf >= 0.50)
    n_pat = int((~known).sum())
    print(f"Patience rejected by the app rule at 0.50: "
          f"{int((~accept[~known]).sum())} of {n_pat}")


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