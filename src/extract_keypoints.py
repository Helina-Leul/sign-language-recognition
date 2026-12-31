import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "hand_landmarker.task"
VIDEO_DIR = ROOT / "data" / "raw" / "all"
SPLIT_CSV = ROOT / "data" / "split.csv"
OUT_NPZ = ROOT / "data" / "keypoints.npz"
FRAME_STEP = 4      # 60 fps -> 15 fps
SEQ_LEN = 30        # fixed length for the model
MAX_HANDS = 2


def make_detector():
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=MAX_HANDS,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
    )
    return vision.HandLandmarker.create_from_options(options)


def extract_clip(detector, path):
    """Return points (30,2,21,3), mask (30,2), and stats."""
    cap = cv2.VideoCapture(str(path))
    pts, masks = [], []
    stats = {"frames": 0, "kept": 0, "any": 0, "both": 0, "right": 0, "left": 0}
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        stats["frames"] += 1
        if i % FRAME_STEP == 0:
            stats["kept"] += 1
            frame = cv2.flip(frame, 1)  # mirror: same view as a mirrored webcam
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = detector.detect(image)
            arr = np.zeros((MAX_HANDS, 21, 3), dtype=np.float32)
            m = np.zeros(MAX_HANDS, dtype=np.uint8)
            hands = sorted(
                res.hand_landmarks or [],
                key=lambda lm: lm[0].x,          # sort by wrist x
            )
            if len(hands) == 1:
                slot = 0 if hands[0][0].x < 0.5 else 1
                arr[slot] = [[p.x, p.y, p.z] for p in hands[0]]
                m[slot] = 1
            elif len(hands) >= 2:
                for slot, lm in enumerate(hands[:MAX_HANDS]):
                    arr[slot] = [[p.x, p.y, p.z] for p in lm]
                    m[slot] = 1
            pts.append(arr)
            masks.append(m)
            stats["left"] += int(m[0])
            stats["right"] += int(m[1])
            stats["any"] += int(m.any())
            stats["both"] += int(m.all())
        i += 1
    cap.release()
    if not pts:
        return (np.zeros((SEQ_LEN, MAX_HANDS, 21, 3), dtype=np.float32),
                np.zeros((SEQ_LEN, MAX_HANDS), dtype=np.uint8), stats)
    pts = np.stack(pts)
    masks = np.stack(masks)
    idx = np.linspace(0, len(pts) - 1, SEQ_LEN).round().astype(int)
    return pts[idx], masks[idx], stats


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"
    detector = make_detector()

    if mode == "test":
        test_files = ["024_001_001.mp4", "036_001_001.mp4", "056_008_001.mp4"]
        for name in test_files:
            t0 = time.time()
            pts, mask, s = extract_clip(detector, VIDEO_DIR / name)
            dt = time.time() - t0
            print(f"{name}: frames {s['frames']}, kept {s['kept']}, "
                  f"any hand {s['any']}, right {s['right']}, left {s['left']}, "
                  f"both {s['both']}, {dt:.1f}s, shape {pts.shape}")
        return

    if mode == "all":
        df = pd.read_csv(SPLIT_CSV)
        names, all_pts, all_masks = [], [], []
        kept_sum, any_sum, useful = 0, 0, 0
        t0 = time.time()
        for k, row in df.iterrows():
            path = VIDEO_DIR / Path(str(row["file"]).replace("\\", "/")).name
            pts, mask, s = extract_clip(detector, path)
            names.append(path.stem)
            all_pts.append(pts)
            all_masks.append(mask)
            kept_sum += s["kept"]
            any_sum += s["any"]
            if s["any"] >= 0.5 * s["kept"]:
                useful += 1
            if (k + 1) % 50 == 0:
                print(f"{k + 1}/{len(df)} clips, {time.time() - t0:.0f}s")
        np.savez_compressed(
            OUT_NPZ,
            names=np.array(names),
            points=np.stack(all_pts).astype(np.float32),
            mask=np.stack(all_masks).astype(np.uint8),
        )
        print("Saved", OUT_NPZ)
        print("Clips:", len(names), "Points shape:", np.stack(all_pts).shape)
        print("Detection rate (any hand):", round(any_sum / kept_sum, 3))
        print("Clips with hand in >= 50% of frames:", useful, "of", len(names))


if __name__ == "__main__":
    main()