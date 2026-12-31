import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from train_rf import clip_features, DROP_SIGNS
from predict import MIN_HAND_RATE

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
RES.mkdir(exist_ok=True)


def main():
    kp = np.load(ROOT / "data" / "keypoints.npz")
    names = [str(n) for n in kp["names"]]
    points, mask = kp["points"], kp["mask"]
    idx = {n: i for i, n in enumerate(names)}

    df = pd.read_csv(ROOT / "data" / "split.csv")
    df["name"] = df["file"].map(lambda p: Path(str(p).replace("\\", "/")).stem)
    df = df[~df["sign_id"].isin(DROP_SIGNS)].reset_index(drop=True)
    rows = [idx[n] for n in df["name"]]
    X = np.stack([clip_features(points[i], mask[i]) for i in rows])

    bundle = joblib.load(ROOT / "models" / "rf_baseline.joblib")
    clf = bundle["model"]

    te = df["split"] == "test"
    df_te = df[te].reset_index(drop=True)
    X_te = X[te.to_numpy()]
    y_te = df_te["sign_id"].to_numpy()

    t0 = time.time()
    pred = clf.predict(X_te)
    ms = (time.time() - t0) / len(y_te) * 1000

    acc = accuracy_score(y_te, pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_te, pred, average="macro", zero_division=0
    )
    labels = sorted(set(df["sign_id"]))
    names_by_id = dict(zip(df["sign_id"], df["sign_name"]))

    print(f"Test clips: {len(y_te)} | accuracy {acc:.3f} | "
          f"macro P {p:.3f} R {r:.3f} F1 {f1:.3f} | {ms:.2f} ms per clip")

    by_subj = {}
    for subj, g in df_te.groupby("subject"):
        m = g.index.to_numpy()
        a = accuracy_score(g["sign_id"], pred[m])
        by_subj[str(subj)] = round(float(a), 4)
        print(f"Subject {subj}: accuracy {a:.3f} ({len(g)} clips)")
    assert sum(len(g) for _, g in df_te.groupby("subject")) == len(y_te)

    print("\nPer-word test report:")
    print(classification_report(
        y_te, pred, labels=labels,
        target_names=[f"{i} {names_by_id[i]}" for i in labels],
        zero_division=0,
    ))

    cm = confusion_matrix(y_te, pred, labels=labels)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels([names_by_id[i] for i in labels], rotation=45, ha="right")
    ax.set_yticklabels([names_by_id[i] for i in labels])
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted word")
    ax.set_ylabel("True word")
    ax.set_title(f"Random Forest - test subjects 009 and 010 (accuracy {acc:.3f})")
    fig.colorbar(im, ax=ax, label="Clips")
    fig.tight_layout()
    fig.savefig(RES / "confusion_rf_test.png", dpi=150)
    plt.close(fig)

        # App behavior: same two rules as src/predict.py at conf_min 0.50.
    conf_min = 0.50
    probs = clf.predict_proba(X_te)
    conf = probs.max(axis=1)
    hand = np.array([float(mask[i].any(axis=1).mean())
                     for i in [idx[n] for n in df_te["name"]]])
    ok_hand = hand >= MIN_HAND_RATE
    accept = ok_hand & (conf >= conf_min)
    correct = pred == y_te
    cov = float(accept.mean())
    acc_acc = float(correct[accept].mean()) if accept.any() else 0.0
    cor_all = float((correct & accept).sum() / len(y_te))
    print(f"\nApp at conf_min {conf_min:.2f}, hand rate >= {MIN_HAND_RATE:.2f}: "
          f"accepted {cov:.1%} | accuracy among accepted {acc_acc:.3f} | "
          f"correct accepted / all {cor_all:.3f}")
    metrics = {
        "model": "RandomForestClassifier n_estimators=300",
        "words": [f"{i} {names_by_id[i]}" for i in labels],
        "dropped_words": ["40 Patience"],
        "test_clips": int(len(y_te)),
        "accuracy": round(float(acc), 4),
        "macro_precision": round(float(p), 4),
        "macro_recall": round(float(r), 4),
        "macro_f1": round(float(f1), 4),
        "accuracy_per_test_subject": by_subj,
        "ms_per_clip": round(float(ms), 2),
        "features": 506,
                "app_at_threshold": {
            "conf_min": conf_min,
            "min_hand_rate": MIN_HAND_RATE,
            "accepted": int(accept.sum()),
            "total": int(len(y_te)),
            "coverage": round(cov, 4),
            "accuracy_among_accepted": round(acc_acc, 4),
            "correct_accepted_over_all": round(cor_all, 4),
            "rejected_low_hand": int((~ok_hand).sum()),
            "rejected_low_conf": int((ok_hand & (conf < conf_min)).sum()),
            "notes": "Rules chosen on validation data only. Rejected clips show NO_SIGN in the app. Accuracy among accepted is not comparable with the 0.887 accuracy on all test clips.",
        },
        "notes": "Test signers 009 and 010 were never used for training, tuning or model selection.",
    }
    with open(RES / "metrics_rf.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print("\nSaved", RES / "confusion_rf_test.png")
    print("Saved", RES / "metrics_rf.json")


if __name__ == "__main__":
    main()
