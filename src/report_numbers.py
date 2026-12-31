"""Print all numbers for the report."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SPLIT_CSV = ROOT / "data" / "split.csv"
KP_NPZ = ROOT / "data" / "keypoints.npz"
MET_JSON = ROOT / "results" / "metrics_rf.json"
MET_GRU = ROOT / "results" / "metrics_gru.json"
DROP_SIGNS = {40}

df = pd.read_csv(SPLIT_CSV)
df = df[~df["sign_id"].isin(DROP_SIGNS)].reset_index(drop=True)

print("=== Data ===")
print("Words:", df["sign_id"].nunique())
print("Clips:", len(df))
print(df["split"].value_counts().to_string())
if "subject" in df.columns:
    for s in ["train", "val", "test"]:
        subs = sorted(df.loc[df["split"] == s, "subject"].unique())
        print(f"  {s} subjects: {subs}")

kp = np.load(KP_NPZ)
names = [str(n) for n in kp["names"]]
idx = {n: i for i, n in enumerate(names)}
df["name"] = df["file"].map(lambda p: Path(str(p).replace("\\", "/")).stem)
mask = kp["mask"]

print("=== Hand detection (share of frames with any hand) ===")
for s in ["train", "val", "test"]:
    ids = [idx[n] for n in df.loc[df["split"] == s, "name"]]
    m = mask[ids]
    print(f"  {s}: {m.any(axis=2).mean():.3f}")

print("=== RF test metrics (results/metrics_rf.json) ===")
print(MET_JSON.read_text())

print("=== GRU test metrics (results/metrics_gru.json) ===")
if MET_GRU.exists():
    print(MET_GRU.read_text())
else:
    print("Missing. Run: python src\\train_gru.py")
