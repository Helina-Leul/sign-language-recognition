from pathlib import Path
import cv2

VIDEO_DIR = Path("data/raw/all")

files = sorted(VIDEO_DIR.glob("*.mp4"))
print("Total videos:", len(files))

signs, subjects, reps, bad = set(), set(), set(), []
for f in files:
    parts = f.stem.split("_")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        bad.append(f.name)
        continue
    signs.add(parts[0])
    subjects.add(parts[1])
    reps.add(parts[2])

print("Signs:", len(signs), "from", min(signs), "to", max(signs))
print("Subjects:", sorted(subjects))
print("Repetitions:", sorted(reps))
print("Bad file names:", len(bad))

# One clip per sign: subject 001, repetition 001
frames, durations, fps, size = [], [], None, None
for s in sorted(signs):
    f = VIDEO_DIR / f"{s}_001_001.mp4"
    cap = cv2.VideoCapture(str(f))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if s == "001":
        ok, frame = cap.read()
        if ok:
            cv2.imwrite("results_sample_frame.jpg", frame)
    cap.release()
    frames.append(n)
    durations.append(n / fps)
    size = f"{w}x{h}"

print("FPS:", round(fps, 1), "Size:", size)
print("Frames: min", min(frames), "max", max(frames),
      "mean", round(sum(frames) / len(frames), 1))
print("Seconds: min", round(min(durations), 2),
      "max", round(max(durations), 2),
      "mean", round(sum(durations) / len(durations), 2))
