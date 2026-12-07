# Gesture to Emoji Recognition System

A Computer Vision web app that reads a hand gesture from a webcam or a photo, then shows the matching emoji on screen in real time.

Built by **Ashna Irfan**, a 5th semester BS Artificial Intelligence student at Green International University, Lahore. This is a group project for the Computer Vision course, made with Muhammad Zeeshan.

## How It Works

The app takes a frame from the webcam or an uploaded photo. MediaPipe HandLandmarker finds 21 landmarks on the hand. A rule based classifier studies the position of each finger, works out which fingers are open or closed, then matches the pattern to a gesture. The result comes back with an annotated image, the gesture name, plus a big emoji.

No dataset is used here. No model training is needed. The rules are written by hand from landmark geometry.

## Gestures It Can Recognise

- Open Palm
- Fist
- Thumbs Up
- Thumbs Down
- Victory
- Pointing Up
- OK Sign
- Rock On
- Call Me
- I Love You
- Three / Four Fingers
- Unknown, for shapes that match no rule

## Tech Stack

- Python
- Flask
- MediaPipe Tasks (HandLandmarker)
- OpenCV
- NumPy
- HTML, CSS, JavaScript

## How To Run

1. Clone this repository.
2. Open a terminal inside the project folder.
3. Install the libraries:

```bash
pip install -r requirements.txt
```

4. Start the app:

```bash
python app.py
```

5. Open this address in a browser:

```text
http://127.0.0.1:5000
```

6. Press **Start Camera** to use the webcam, or upload a photo of a hand.

The hand landmarker model file `hand_landmarker.task` is included in this repository, so the app also works without an internet connection after the libraries are installed.

## Project Structure

```text
gesture-to-emoji-recognition-system/
├── app.py                  Flask server with the /predict route
├── gesture_logic.py        Hand detection plus gesture classification
├── test_classifier.py      Automatic tests for the classifier rules
├── requirements.txt        Library list
├── hand_landmarker.task    MediaPipe hand landmark model
├── templates/
│   └── index.html          Web page with camera view plus results
└── outputs/                Sample output screenshots
```

## Sample Outputs

Victory gesture:

![Victory](outputs/output_1_victory.png)

OK Sign:

![OK Sign](outputs/output_2_ok_sign.png)

Rock On:

![Rock On](outputs/output_4_rock_on.png)

A hand shape that matches no rule is honestly reported as Unknown:

![Unknown](outputs/output_3_unknown_gesture.png)

## Testing

The classifier rules are covered by automatic tests built from synthetic landmarks:

```bash
python test_classifier.py
```

All 12 test cases pass.

## Author

**Ashna Irfan** — BS Artificial Intelligence, 5th Semester
Green International University, Lahore, Pakistan
