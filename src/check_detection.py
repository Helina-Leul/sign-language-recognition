from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "hand_landmarker.task"
VIDEO_DIR = ROOT / "data" / "raw" / "all"
FRAME_STEP = 4

CLIPS = [
    "024_001_001.mp4", "028_002_001.mp4", "030_003_001.mp4",
    "033_004_001.mp4", "036_001_001.mp4", "040_005_001.mp4",
    "050_002_001.mp4", "051_003_001.mp4", "056_008_001.mp4",
    "057_004_001.mp4", "059_006_001.mp4", "061_007_001.mp4",
]


def make_detector(conf):
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=conf,
        min_hand_presence_confidence=conf,
    )
    return vision.HandLandmarker.create_from_options(options)


def scan(detector, path):
    cap = cv2.VideoCapture(str(path))
    kept = any_h = both_h = single = 0
    right_label = left_label = 0
    xs = []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % FRAME_STEP == 0:
            kept += 1
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = detector.detect(image)
            hands = list(zip(res.handedness or [], res.hand_landmarks or []))
            if hands:
                any_h += 1
            if len(hands) >= 2:
                both_h += 1
            if len(hands) == 1:
                single += 1
                hd, lm = hands[0]
                xs.append(lm[0].x)  # wrist x position
                if hd[0].category_name == "Right":
                    right_label += 1
                else:
                    left_label += 1
        i += 1
    cap.release()
    return kept, any_h, both_h, single, right_label, left_label, xs


for conf in (0.5, 0.3):
    print(f"=== confidence {conf} ===")
    det = make_detector(conf)
    for name in CLIPS:
        kept, any_h, both_h, single, rl, ll, xs = scan(det, VIDEO_DIR / name)
        xinfo = f"x~{sum(xs) / len(xs):.2f}" if xs else "x~-"
        print(f"{name}: kept {kept:2d} | any {any_h:2d} ({any_h / kept:.2f}) "
              f"| both {both_h:2d} | single {single:2d} labels R{rl}/L{ll} {xinfo}")
