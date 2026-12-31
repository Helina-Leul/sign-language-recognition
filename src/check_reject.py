"""Pick the minimum hand-detection rate from validation data only."""

from pathlib import Path

import numpy as np
import pandas as pd

from predict import load_model
from train_rf import KP_NPZ, SPLIT_CSV, DROP_SIGNS, clip_features

CONF_MIN = 0.50

kp = np.load(KP_NPZ)
names = [str(n) for n in kp["names"]]
idx = {n: i for i, n in enumerate(names)}
points, mask = kp["points"], kp["mask"]

df = pd.read_csv(SPLIT_CSV)
df["name"] = df["file"].map(lambda p: Path(p).stem)
df = df[df["split"] == "val"].reset_index(drop=True)

clf, labels = load_model()
X = np.stack([clip_features(points[idx[n]], mask[idx[n]]) for n in df["name"]])
probs = clf.predict_proba(X)
conf = probs.max(axis=1)
pred_id = clf.classes_[probs.argmax(axis=1)]
true_id = df["sign_id"].to_numpy()
hand = np.array([float(mask[idx[n]].any(axis=1).mean()) for n in df["name"]])

known = (~df["sign_id"].isin(DROP_SIGNS)).to_numpy()   # 15 supported words
unknown = ~known                                       # Patience: not trained

print(f"Val supported clips: {int(known.sum())} | unsupported (Patience): {int(unknown.sum())}")
print("min_hand  kept%  acc(kept)  correct/all  Patience rejected")
for r in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
    hm = hand >= r
    accept = hm & (conf >= CONF_MIN)          # the app accepts a word only if BOTH pass
    k = accept[known]
    tk, pk = true_id[known], pred_id[known]
    acc_kept = float((pk[k] == tk[k]).mean()) if k.any() else 0.0
    correct_all = float((pk[k] == tk[k]).sum() / known.sum())
    pat_rej = int((~accept[unknown]).sum())
    print(f"{r:8.2f}  {k.mean() * 100:5.1f}  {acc_kept:9.3f}  {correct_all:11.3f}  {pat_rej}/{int(unknown.sum())}")

print("\nPatience val clips (hand rate, confidence):")
for n, h, c in zip(df["name"][unknown], hand[unknown], conf[unknown]):
    print(f"  {n}  hand {h:.2f}  conf {c:.2f}")