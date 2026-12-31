from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
kp = np.load(ROOT / "data" / "keypoints.npz")
names = [str(n) for n in kp["names"]]
mask = kp["mask"]                       # (800, 30, 2)

any_f = mask.any(axis=2).mean(axis=1)   # share of frames with >= 1 hand
both_f = mask.all(axis=2).mean(axis=1)  # share of frames with 2 hands

df = pd.read_csv(ROOT / "data" / "split.csv")
df["name"] = df["file"].map(lambda p: Path(str(p).replace("\\", "/")).stem)
det = pd.DataFrame({"name": names, "any_rate": any_f, "both_rate": both_f})
df = df.merge(det, on="name", how="left")
print("Rows with no keypoints:", int(df["any_rate"].isna().sum()))

by_sign = df.groupby(["sign_id", "sign_name"]).agg(
    clips=("name", "size"),
    det_rate=("any_rate", "mean"),
    useful=("any_rate", lambda s: int((s >= 0.5).sum())),
    both_rate=("both_rate", "mean"),
).reset_index()
by_sign["det_rate"] = by_sign["det_rate"].round(3)
by_sign["both_rate"] = by_sign["both_rate"].round(3)
print("\nPer word (any_rate = hand in frame, both_rate = two hands in frame):")
print(by_sign.to_string(index=False))

print("\nBy split:")
print(df.groupby("split").agg(
    clips=("name", "size"),
    det_rate=("any_rate", "mean"),
    useful=("any_rate", lambda s: int((s >= 0.5).sum())),
).round(3).to_string())

print("\nClips with zero hand frames:", int((df["any_rate"] == 0).sum()))
worst = df.sort_values("any_rate").head(10)
print("\n10 weakest clips:")
print(worst[["name", "sign_name", "split", "any_rate"]].round(3).to_string(index=False))
