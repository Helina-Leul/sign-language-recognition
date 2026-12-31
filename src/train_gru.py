import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

ROOT = Path(__file__).resolve().parent.parent
KP_NPZ = ROOT / "data" / "keypoints.npz"
SPLIT_CSV = ROOT / "data" / "split.csv"
MODEL_OUT = ROOT / "models" / "gru_baseline.pt"
DROP_SIGNS = {40}
N_LM = 21
IN_DIM = 2 * N_LM * 2 + 2        # 86
HIDDEN = 64
EPOCHS = 80
BATCH = 32
LR = 1e-3
SEED = 0


def norm_clip(pts, mask):
    """pts (30,2,21,3), mask (30,2) -> (30, 86)."""
    T = pts.shape[0]
    xy = np.zeros((T, 2, N_LM * 2), dtype=np.float32)
    for s in range(2):
        for t in range(T):
            if not mask[t, s]:
                continue
            v = pts[t, s, :, :2] - pts[t, s, 0, :2]
            size = np.linalg.norm(v[12])
            if size < 1e-6:
                continue
            xy[t, s] = (v / size).reshape(-1)
    return np.concatenate([xy.reshape(T, -1), mask.astype(np.float32)], axis=1)


class SignGRU(nn.Module):
    def __init__(self, in_dim=IN_DIM, hidden=HIDDEN, n_classes=15):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU())
        self.gru = nn.GRU(64, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(hidden, n_classes))

    def forward(self, x):
        out, _ = self.gru(self.inp(x))
        return self.head(out[:, -1])


def augment(xb):
    x = xb.clone()
    noise = torch.randn_like(x[:, :, :84]) * 0.02
    scale = torch.empty(x.shape[0], 1, 1).uniform_(0.9, 1.1)
    x[:, :, :84] = (xb[:, :, :84] + noise) * scale
    return x


def make_batches(X, y, idx, bs, shuffle, rng):
    order = idx.copy()
    if shuffle:
        rng.shuffle(order)
    for i in range(0, len(order), bs):
        j = order[i:i + bs]
        yield torch.from_numpy(X[j]), torch.from_numpy(y[j])


@torch.no_grad()
def predict(model, X):
    model.eval()
    out = []
    for i in range(0, len(X), 128):
        out.append(model(torch.from_numpy(X[i:i + 128])).argmax(1).numpy())
    return np.concatenate(out)


def main():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    kp = np.load(KP_NPZ)
    names = [str(n) for n in kp["names"]]
    points, mask = kp["points"], kp["mask"]
    idx = {n: i for i, n in enumerate(names)}

    df = pd.read_csv(SPLIT_CSV)
    df["name"] = df["file"].map(lambda p: Path(str(p).replace("\\", "/")).stem)
    df = df[~df["sign_id"].isin(DROP_SIGNS)].reset_index(drop=True)
    rows = [idx[n] for n in df["name"]]

    X = np.stack([norm_clip(points[i], mask[i]) for i in rows]).astype(np.float32)
    labels = sorted(df["sign_id"].unique())
    lab2i = {v: k for k, v in enumerate(labels)}
    y = np.array([lab2i[v] for v in df["sign_id"]], dtype=np.int64)
    split = df["split"].to_numpy()
    tr = np.where(split == "train")[0]
    va = np.where(split == "val")[0]
    te = np.where(split == "test")[0]
    print(f"Input: {X.shape} | train {len(tr)} val {len(va)} test {len(te)} | words {len(labels)}")

    model = SignGRU(n_classes=len(labels))
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    best_val, best_state, best_epoch = -1.0, None, 0
    t0 = time.time()

    for ep in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for xb, yb in make_batches(X, y, tr, BATCH, True, rng):
            xb = augment(xb)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
        val_acc = accuracy_score(y[va], predict(model, X[va]))
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = ep
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0 or ep == 1:
            print(f"epoch {ep:2d} | train loss {total / len(tr):.3f} | val acc {val_acc:.3f}")
    model.load_state_dict(best_state)
    print(f"Best val acc {best_val:.3f} at epoch {best_epoch} | {time.time() - t0:.0f}s")

    for nm, ids in (("train", tr), ("val", va), ("test", te)):
        print(f"{nm:5s}: {accuracy_score(y[ids], predict(model, X[ids])):.3f} ({len(ids)} clips)")

    pred = predict(model, X[te])
    p, r, f1, _ = precision_recall_fscore_support(
        y[te], pred, average="macro", zero_division=0
    )
    print(f"Test macro: precision {p:.3f}, recall {r:.3f}, F1 {f1:.3f}")

    names_by_id = dict(zip(df["sign_id"], df["sign_name"]))
    target = [f"{labels[i]} {names_by_id[labels[i]]}" for i in range(len(labels))]
    print("\nPer-word test report:")
    print(classification_report(y[te], pred, target_names=target, zero_division=0))
    print("Confusion matrix (rows = true, cols = predicted):")
    print("      " + " ".join(f"{i:>4d}" for i in labels))
    for i, row in zip(labels, confusion_matrix(y[te], pred)):
        print(f"{i:>4d}  " + " ".join(f"{v:>4d}" for v in row))

    model.eval()
    t0 = time.time()
    with torch.no_grad():
        for i in te:
            model(torch.from_numpy(X[i:i + 1]))
    ms = (time.time() - t0) / len(te) * 1000
    print(f"\nPrediction time: {ms:.2f} ms per clip")

    metrics = {
        "model": "GRU hidden=64 epochs=80 (comparison only)",
        "words": [f"{int(v)} {names_by_id[v]}" for v in labels],
        "dropped_words": ["40 Patience"],
        "train_clips": int(len(tr)),
        "val_clips": int(len(va)),
        "test_clips": int(len(te)),
        "train_accuracy": round(float(accuracy_score(y[tr], predict(model, X[tr]))), 4),
        "val_accuracy": round(float(best_val), 4),
        "accuracy": round(float(accuracy_score(y[te], pred)), 4),
        "macro_precision": round(float(p), 4),
        "macro_recall": round(float(r), 4),
        "macro_f1": round(float(f1), 4),
        "best_epoch": int(best_epoch),
        "ms_per_clip": round(float(ms), 2),
        "notes": "Comparison model only. The app uses the Random Forest. Test signers 009 and 010 were never used for training or model selection.",
    }
    RES = ROOT / "results"
    RES.mkdir(exist_ok=True)
    with open(RES / "metrics_gru.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print("Saved", RES / "metrics_gru.json")

    MODEL_OUT.parent.mkdir(exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "labels": [int(v) for v in labels],
        "in_dim": IN_DIM,
        "hidden": HIDDEN,
    }, MODEL_OUT)
    print("Saved", MODEL_OUT)


if __name__ == "__main__":
    main()
