"""Sign Language Word Recognition app: upload tab + live webcam tab."""

import threading
import time
from collections import deque
from pathlib import Path

import cv2
import gradio as gr
import mediapipe as mp
import numpy as np

from extract_keypoints import extract_clip, make_detector
from predict import MIN_HAND_RATE, NO_SIGN, load_model, predict_points

CLF, LABELS = load_model()
DETECTOR = make_detector()

# Webcam settings
WIN = 30            # samples in the window (about 2 seconds)
STEP = 0.066        # seconds between samples (about 15 per second)
TICK_READ = 0.15    # seconds of camera reading in one tick
TICK_EVERY = 0.20   # seconds between ticks

LIVE = {
    "cap": None,
    "det": None,
    "on": False,
    "last": 0.0,
    "buf": deque(maxlen=WIN),
    "mask": deque(maxlen=WIN),
    "preview": None,
    "lock": threading.Lock(),
}


def _reject_reason(word, any_frames, min_hand):
    """Explain why the app shows NO_SIGN."""
    if word != NO_SIGN:
        return ""
    if any_frames < min_hand:
        return "\nReason: too few frames with a hand."
    return "\nReason: confidence is below 0.50."


# ---------- Upload tab ----------

def recognize(video_path):
    if not video_path:
        return "Please upload a short video.", "", {}
    pts, mask, _ = extract_clip(DETECTOR, Path(video_path))
    word, conf, top = predict_points(CLF, LABELS, pts, mask)
    any_frames = int(mask.any(axis=1).sum())
    both_frames = int(mask.all(axis=1).sum())
    min_hand = int(np.ceil(MIN_HAND_RATE * len(mask)))
    detail = (
        f"Frames with a hand: {any_frames} of {len(mask)} | "
        f"two hands: {both_frames} frames\n"
        f"Top word confidence: {conf:.2f} | threshold: 0.50 | "
        f"min hand frames: {min_hand}"
    )
    detail += _reject_reason(word, any_frames, min_hand)
    return word, detail, {w: p for w, p in top}


# ---------- Webcam tab ----------

def _open_camera():
    """Open the first camera. Try Windows DirectShow first."""
    for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
        cap = cv2.VideoCapture(0, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            return cap
        cap.release()
    return None


def _sample(det, rgb):
    """One mirrored RGB frame -> hand slots (2,21,3) and mask (2,).
    Same slot rule as extract_keypoints.py."""
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    res = det.detect(image)
    arr = np.zeros((2, 21, 3), dtype=np.float32)
    m = np.zeros(2, dtype=np.uint8)
    hands = sorted(res.hand_landmarks or [], key=lambda lm: lm[0].x)
    if len(hands) == 1:
        slot = 0 if hands[0][0].x < 0.5 else 1
        arr[slot] = [[p.x, p.y, p.z] for p in hands[0]]
        m[slot] = 1
    elif len(hands) >= 2:
        for slot, lm in enumerate(hands[:2]):
            arr[slot] = [[p.x, p.y, p.z] for p in lm]
            m[slot] = 1
    return arr, m


def start_cam():
    with LIVE["lock"]:
        if LIVE["on"]:
            return "Camera is already on."
        cap = _open_camera()
        if cap is None:
            return "No camera found. Close apps that use the camera, then press Start again."
        if LIVE["det"] is None:
            LIVE["det"] = make_detector()
        LIVE["cap"] = cap
        LIVE["buf"].clear()
        LIVE["mask"].clear()
        LIVE["last"] = 0.0
        LIVE["preview"] = None
        LIVE["on"] = True
    return "Camera is on. Show one sign and hold it for about 2 seconds."


def stop_cam():
    with LIVE["lock"]:
        LIVE["on"] = False
        if LIVE["cap"] is not None:
            LIVE["cap"].release()
            LIVE["cap"] = None
        LIVE["buf"].clear()
        LIVE["mask"].clear()
        LIVE["preview"] = None
    return "Camera is off."


def tick():
    """Runs every TICK_EVERY seconds while the camera is on."""
    if not LIVE["on"]:
        return gr.update(), gr.update(), gr.update(), gr.update()

    with LIVE["lock"]:
        cap = LIVE["cap"]
        det = LIVE["det"]
        t_end = time.monotonic() + TICK_READ
        got_frame = False
        while time.monotonic() < t_end:
            ok, frame = cap.read()
            if not ok:
                break
            got_frame = True
            flipped = cv2.flip(frame, 1)                    # mirror
            rgb = cv2.cvtColor(flipped, cv2.COLOR_BGR2RGB)
            LIVE["preview"] = rgb
            now = time.monotonic()
            if now - LIVE["last"] < STEP:
                continue                                    # too soon: skip
            LIVE["last"] = now
            arr, m = _sample(det, rgb)
            LIVE["buf"].append(arr)
            LIVE["mask"].append(m)

        if not got_frame and LIVE["preview"] is None:
            return None, "Camera error", "Press Stop, then Start.", {}
        if not got_frame and LIVE["preview"] is not None:
            # Camera did not send a frame in this tick. Keep the last result.
            word = LIVE.get("word", NO_SIGN)
            detail = LIVE.get("detail", "")
            top = LIVE.get("top", {})
            return LIVE["preview"], word, detail, top

        preview = LIVE["preview"]
        n = len(LIVE["buf"])
        if n < WIN:
            return preview, f"Warming up {n}/{WIN}...", "Keep your hand in the frame.", {}

        pts = np.stack(LIVE["buf"])
        mask = np.stack(LIVE["mask"])
        word, conf, top = predict_points(CLF, LABELS, pts, mask)
        any_frames = int(mask.any(axis=1).sum())
        both_frames = int(mask.all(axis=1).sum())
        min_hand = int(np.ceil(MIN_HAND_RATE * WIN))
        detail = (
            f"Frames with a hand: {any_frames} of {WIN} | "
            f"two hands: {both_frames} frames\n"
            f"Top word confidence: {conf:.2f} | threshold: 0.50 | "
            f"min hand frames: {min_hand}"
        )
        detail += _reject_reason(word, any_frames, min_hand)
        top_dict = {w: p for w, p in top}
        LIVE["word"] = word
        LIVE["detail"] = detail
        LIVE["top"] = top_dict
        return preview, word, detail, top_dict


CSS = """
.big-word textarea {
    font-size: 34px !important;
    font-weight: 700;
    text-align: center;
    color: #143d73;
}
"""

with gr.Blocks(title="Sign Language Word Recognition", css=CSS) as demo:
    gr.Markdown(
        "# Sign Language Word Recognition\n"
        "This app shows **one word**, not a sentence. "
        "It is trained on 15 words from the LSA64 dataset."
    )

    with gr.Tabs():
        with gr.TabItem("Upload video"):
            with gr.Row():
                video = gr.Video(label="Sign clip", sources=["upload"], width=420)
                with gr.Column():
                    word_out = gr.Textbox(label="Predicted word", elem_classes="big-word")
                    details = gr.Textbox(label="Details", lines=3)
                    top_out = gr.Label(label="Top 3 probabilities", num_top_classes=3)
            btn = gr.Button("Recognize", variant="primary")
            btn.click(recognize, inputs=video, outputs=[word_out, details, top_out])

        with gr.TabItem("Live webcam"):
            gr.Markdown(
                "Press **Start camera**. Wait for **Warming up 30/30**. "
                "Show one sign and hold it for about 2 seconds. "
                "The view is mirrored, like a mirror."
            )
            with gr.Row():
                preview = gr.Image(label="Camera view", height=340)
                with gr.Column():
                    live_word = gr.Textbox(label="Predicted word", elem_classes="big-word")
                    live_details = gr.Textbox(label="Details", lines=3)
                    live_top = gr.Label(label="Top 3 probabilities", num_top_classes=3)
            with gr.Row():
                start_btn = gr.Button("Start camera", variant="primary")
                stop_btn = gr.Button("Stop camera")
            status = gr.Textbox(label="Camera status", interactive=False)
            start_btn.click(start_cam, outputs=status)
            stop_btn.click(stop_cam, outputs=status)

    timer = gr.Timer(TICK_EVERY)
    timer.tick(tick, outputs=[preview, live_word, live_details, live_top])

if __name__ == "__main__":
    demo.launch()
