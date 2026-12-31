"""List the 3 clearest test clips for each word (ranked by hand detection)."""

from pathlib import Path

import numpy as np
import pandas as pd

from predict import load_model, predict_points

ROOT = Path(__file__).resolve().parent.parent
kp = np.load(ROOT / "data" / "keypoints.npz")
names = [str(n) for n in kp["names"]]
idx = {n: i for i, n in enumerate(names)}
points, mask = kp["points"], kp["mask"]

df = pd.read_csv(ROOT / "data" / "split.csv")
df = df[(df["split"] == "test") & (~df["sign_id"].isin([40]))].copy()
df["name"] = df["file"].map(lambda p: Path(str(p).replace("\\", "/")).stem)
df["hand"] = [float(mask[idx[n]].any(axis=1).mean()) for n in df["name"]]
df["both"] = [float(mask[idx[n]].all(axis=1).mean()) for n in df["name"]]

clf, labels = load_model()
res = [predict_points(clf, labels, points[idx[n]], mask[idx[n]]) for n in df["name"]]
df["pred"] = [r[0] for r in res]
df["conf"] = [r[1] for r in res]

df = df.sort_values(["sign_id", "hand"], ascending=[True, False])
print(f"{'word':<16} {'file':<22} {'hand%':>6} {'both%':>6} {'pred':<16} {'conf':>5}")
for _, r in df.groupby("sign_id", sort=True).head(3).iterrows():
    w = f"{int(r['sign_id'])} {r['sign_name']}"
    print(f"{w:<16} {r['name']:<22} {r['hand'] * 100:6.1f} "
          f"{r['both'] * 100:6.1f} {r['pred']:<16} {r['conf']:5.2f}")
