from pathlib import Path
import pandas as pd

VIDEO_DIR = Path("data/raw/all")
OUT = Path("data/split.csv")

SIGNS = {
    "024": "Argentina", "028": "Where", "030": "Birthday",
    "033": "Hungry", "036": "Music", "040": "Patience",
    "042": "Deaf", "046": "Candy", "050": "Accept",
    "051": "Thanks", "056": "Help", "057": "Dance",
    "059": "Buy", "061": "Run", "063": "Give", "064": "Find",
}
TRAIN_SUBJECTS = {"001", "002", "003", "004", "005", "006", "007"}
VAL_SUBJECTS = {"008"}

rows = []
for f in sorted(VIDEO_DIR.glob("*.mp4")):
    sign, subject, rep = f.stem.split("_")
    if sign not in SIGNS:
        continue
    if subject in TRAIN_SUBJECTS:
        split = "train"
    elif subject in VAL_SUBJECTS:
        split = "val"
    else:
        split = "test"
    rows.append({
        "file": str(f), "sign_id": sign, "sign_name": SIGNS[sign],
        "subject": subject, "repetition": rep, "split": split,
    })

df = pd.DataFrame(rows)
print("Total clips:", len(df))
print(df["split"].value_counts().to_string())
print("\nClips per sign and split:")
print(df.groupby(["sign_id", "sign_name", "split"]).size().unstack(fill_value=0).to_string())
print("\nSubjects per split:")
for s in ["train", "val", "test"]:
    print(" ", s, sorted(df[df["split"] == s]["subject"].unique()))
overlap = set(df[df["split"] == "train"]["subject"]) & set(df[df["split"] == "test"]["subject"])
print("Train/test subject overlap:", len(overlap))
df.to_csv(OUT, index=False)
print("Saved", OUT)
