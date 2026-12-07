"""
Gesture to Emoji Recognition System
------------------------------------
Core logic: MediaPipe HandLandmarker gives 21 hand landmarks for a
detected hand. This module classifies those landmarks into a gesture
with simple rules (which fingers are extended, thumb direction,
fingertip distances) and maps every gesture to an emoji.

The classify_gesture() function is pure Python - it only needs the
21 (x, y) landmark points - so it can be tested without a camera.
"""

import math

# Landmark indexes (MediaPipe Hands standard)
WRIST = 0
THUMB_IP, THUMB_TIP = 3, 4
FINGERS = {          # name: (tip index, pip index)
    "index": (8, 6),
    "middle": (12, 10),
    "ring": (16, 14),
    "pinky": (20, 18),
}
PINKY_MCP = 17

# gesture name -> emoji
GESTURES = {
    "Open Palm": "\U0001F590",
    "Four Fingers": "\U0001F590",
    "Fist": "\u270A",
    "Thumbs Up": "\U0001F44D",
    "Thumbs Down": "\U0001F44E",
    "Victory": "\u270C",
    "Pointing Up": "\u261D",
    "OK Sign": "\U0001F44C",
    "Rock On": "\U0001F918",
    "Call Me": "\U0001F919",
    "I Love You": "\U0001F91F",
    "Three": "3\uFE0F\u20E3",
    "Unknown": "\U0001F914",
}

# Which landmarks are joined by lines when drawing the hand
HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6),
                    (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
                    (9, 13), (13, 14), (14, 15), (15, 16), (13, 17),
                    (17, 18), (18, 19), (19, 20), (0, 17)]


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def extended_fingers(lm):
    """Return a dict {finger_name: True/False} for the 21 landmarks lm."""
    wrist = lm[WRIST]
    result = {}
    for name, (tip, pip) in FINGERS.items():
        # A finger is extended when its tip is farther from the wrist
        # than its middle (PIP) joint.
        result[name] = _dist(lm[tip], wrist) > _dist(lm[pip], wrist)
    # Thumb: extended when its tip is farther from the pinky base
    # than its own IP joint is.
    result["thumb"] = _dist(lm[THUMB_TIP], lm[PINKY_MCP]) > _dist(lm[THUMB_IP], lm[PINKY_MCP])
    return result


def classify_gesture(lm):
    """Classify 21 hand landmarks. Returns (gesture_name, emoji)."""
    if lm is None or len(lm) != 21:
        return ("No Hand", "")

    ext = extended_fingers(lm)
    fingers = [ext["index"], ext["middle"], ext["ring"], ext["pinky"]]
    up = {name for name, is_up in ext.items() if is_up}

    # OK sign: thumb tip touches index tip, other three fingers up.
    if _dist(lm[THUMB_TIP], lm[8]) < 0.06 and ext["middle"] and ext["ring"] and ext["pinky"]:
        name = "OK Sign"
        return name, GESTURES[name]

    # Thumbs up / down: only the thumb is extended.
    if ext["thumb"] and not any(fingers):
        name = "Thumbs Up" if lm[THUMB_TIP][1] < lm[2][1] else "Thumbs Down"
        return name, GESTURES[name]

    combos = {
        frozenset(["thumb", "index", "pinky"]): "I Love You",
        frozenset(["index", "pinky"]): "Rock On",
        frozenset(["thumb", "pinky"]): "Call Me",
        frozenset(["index", "middle"]): "Victory",
        frozenset(["index"]): "Pointing Up",
        frozenset(["index", "middle", "ring"]): "Three",
        frozenset(["index", "middle", "ring", "pinky"]): "Four Fingers",
        frozenset(["thumb", "index", "middle", "ring", "pinky"]): "Open Palm",
        frozenset(): "Fist",
    }
    name = combos.get(frozenset(up), "Unknown")
    return name, GESTURES[name]


def _get_detector():
    """Create the MediaPipe HandLandmarker (downloads its model once)."""
    import os
    import urllib.request
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "hand_landmarker.task")
    if not os.path.exists(model_path):
        url = ("https://storage.googleapis.com/mediapipe-models/"
               "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
        urllib.request.urlretrieve(url, model_path)

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        num_hands=1,
        min_hand_detection_confidence=0.5)
    return vision.HandLandmarker.create_from_options(options)


def detect_and_classify(image_bgr):
    """
    Find the hand in an OpenCV (BGR) image with MediaPipe, draw its
    landmarks, and classify the gesture.
    Returns (gesture_name, emoji, annotated_image_bgr, landmarks_or_None).
    """
    import cv2
    import numpy as np
    import mediapipe as mp

    if not hasattr(detect_and_classify, "_detector"):
        detect_and_classify._detector = _get_detector()
    detector = detect_and_classify._detector

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                        data=np.ascontiguousarray(rgb))
    result = detector.detect(mp_image)

    annotated = image_bgr.copy()
    if not result.hand_landmarks:
        return ("No Hand Detected", "", annotated, None)

    hand = result.hand_landmarks[0]
    h, w = annotated.shape[:2]
    points = [(int(p.x * w), int(p.y * h)) for p in hand]
    for a, b in HAND_CONNECTIONS:
        cv2.line(annotated, points[a], points[b], (0, 255, 0), 2)
    for px, py in points:
        cv2.circle(annotated, (px, py), 3, (0, 0, 255), -1)

    lm = [(p.x, p.y) for p in hand]
    name, emoji = classify_gesture(lm)
    return (name, emoji, annotated, lm)
