from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import cv2
import numpy as np
import base64
import math
import os
import urllib.request
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Download hand landmarker model on first run (~6MB, cached after that)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hand_landmarker.task')
MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'

if not os.path.exists(MODEL_PATH):
    print("Downloading MediaPipe hand landmarker model (~6MB)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Model ready.")

_detector = mp_vision.HandLandmarker.create_from_options(
    mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )
)


def detect_pressure(img, pen_tip_xy=None) -> dict:
    h, w = img.shape[:2]
    paper_y = int(h * 0.55)
    paper = img[paper_y:, :]

    hsv = cv2.cvtColor(paper, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    hue = hsv[:, :, 0]

    ink_mask = (sat > 80).astype(np.uint8) * 255
    blue_mask = ((hue >= 85) & (hue <= 135) & (sat < 140)).astype(np.uint8) * 255
    ink_mask = cv2.subtract(ink_mask, blue_mask)

    # Blank out the pen tip region so the pen body isn't mistaken for ink
    if pen_tip_xy is not None:
        px, py = int(pen_tip_xy[0]), int(pen_tip_xy[1]) - paper_y
        cv2.circle(ink_mask, (px, py), 50, 0, -1)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ink_mask = cv2.morphologyEx(ink_mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(ink_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    widths = []
    for c in contours:
        if cv2.contourArea(c) < 600:  # must be a real stroke, not a speck
            continue
        rect = cv2.minAreaRect(c)
        stroke_w = min(rect[1])
        if stroke_w > 0:
            widths.append(stroke_w)

    if not widths:
        return {"pressure": "unknown", "stroke_width": None, "pressure_feedback": None}

    avg_width = float(np.median(widths))

    if avg_width < 5:
        level, pressure_feedback = "light", "Light pressure"
    elif avg_width < 12:
        level, pressure_feedback = "medium", "Medium pressure"
    else:
        level, pressure_feedback = "heavy", "Heavy pressure"

    return {"pressure": level, "stroke_width": round(avg_width, 1), "pressure_feedback": pressure_feedback}


def detect_pen_angle(image_bytes: bytes) -> dict:
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        return {"error": "Could not decode image"}

    img = cv2.resize(img, (320, 240))

    no_hand = {
        "angle": None,
        "feedback": "No hand detected — point camera at your writing hand",
        "score": 0,
        "pressure": "unknown", "stroke_width": None, "pressure_feedback": None,
    }

    rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = _detector.detect(mp_img)

    if not result.hand_landmarks:
        return no_hand

    lm = result.hand_landmarks[0]
    h, w = img.shape[:2]

    def pt(idx):
        return np.array([lm[idx].x * w, lm[idx].y * h])

    wrist = pt(0)
    index_mcp = pt(5)
    middle_mcp = pt(9)
    pinky_mcp = pt(17)
    index_tip = pt(8)  # index fingertip ≈ pen tip location

    pressure_result = detect_pressure(img, pen_tip_xy=index_tip)

    knuckle_center = (index_mcp + middle_mcp) / 2
    direction = knuckle_center - wrist

    pen_angle = math.degrees(math.atan2(abs(direction[1]), abs(direction[0])))

    # Detect if hand is rotated toward camera (pen tip pointing at lens)
    knuckle_spread = abs(index_mcp[0] - pinky_mcp[0])
    facing_camera = knuckle_spread < 20

    if facing_camera:
        feedback = "Pen is pointing at the camera — tilt so the shaft is visible"
        score = 30
    elif pen_angle <= 65:
        feedback = "Great pen angle!"
        score = 100
    else:
        feedback = "Pen is too upright — tilt it toward the paper"
        score = 50

    return {
        "angle": round(pen_angle, 1),
        "feedback": feedback,
        "score": score,
        **pressure_result,
    }



@app.get("/")
def root():
    return {"status": "calli backend running"}


class ImageRequest(BaseModel):
    image: str


@app.post("/analyze")
async def analyze_frame(request: ImageRequest):
    contents = base64.b64decode(request.image)
    result = detect_pen_angle(contents)
    return result


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
