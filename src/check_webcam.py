# Test: does the webcam see my hand?
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

base = mp_python.BaseOptions(model_asset_path="models/hand_landmarker.task")
options = vision.HandLandmarkerOptions(base_options=base, num_hands=2)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

# 1. Let the camera settle: read and drop 10 frames
for _ in range(10):
    cap.read()

# 2. Check 30 frames
counts = []
best_frame = None
best_count = 0

for i in range(30):
    ok, frame = cap.read()
    if not ok:
        break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(image)
    n = len(result.hand_landmarks)
    counts.append(n)
    if n > best_count:
        best_count = n
        best_frame = frame.copy()

cap.release()

print("Hands per frame:", counts)
print("Frames with at least one hand:", sum(1 for c in counts if c > 0), "of", len(counts))
print("Brightness of last frame:", round(frame.mean(), 1))  # 0 = black, 255 = white

# 3. Save the best frame so we can look at it
if best_frame is not None:
    cv2.imwrite("results_webcam_test.jpg", best_frame)
    print("Saved results_webcam_test.jpg")
