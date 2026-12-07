"""
Gesture to Emoji Recognition System - Flask web app
Run:  python app.py   then open  http://127.0.0.1:5000
The browser uses the webcam, sends frames to /predict, and the server
replies with the gesture name, its emoji and the landmark image.
"""
import base64
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify
from gesture_logic import detect_and_classify

app = Flask(__name__)


def decode_image(data_url):
    header, encoded = data_url.split(",", 1)
    img_bytes = base64.b64decode(encoded)
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def encode_image(img):
    ok, buf = cv2.imencode(".jpg", img)
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    img = decode_image(data["image"])
    if img is None:
        return jsonify({"gesture": "Invalid image", "emoji": "", "image": ""})
    img = cv2.flip(img, 1)  # mirror view, like a selfie camera
    name, emoji, annotated, _lm = detect_and_classify(img)
    return jsonify({"gesture": name, "emoji": emoji,
                    "image": encode_image(annotated)})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
