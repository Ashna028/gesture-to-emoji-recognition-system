"""
Tests for the gesture classifier - no camera needed.
Builds fake landmark sets for known gestures and checks the results.
Run:  python test_classifier.py
"""
from gesture_logic import classify_gesture


def make_hand(extended, thumb_dir="up", ok_sign=False):
    """Build 21 fake landmarks. extended = set of finger names that are up."""
    lm = [(0.5, 0.9)] * 21          # wrist at 0, rest filled below
    bases = {"index": (0.43, 0.56), "middle": (0.52, 0.53),
             "ring": (0.61, 0.56), "pinky": (0.69, 0.60)}
    joints = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12),
              "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}
    for name, (bx, by) in bases.items():
        mcp, pip, dip, tip = joints[name]
        lm[mcp] = (bx, by)
        if name in extended:
            lm[pip] = (bx, by - 0.11); lm[dip] = (bx, by - 0.20); lm[tip] = (bx, by - 0.29)
        else:
            lm[pip] = (bx, by - 0.07); lm[dip] = (bx, by - 0.03); lm[tip] = (bx, by + 0.03)
    # thumb joints 1..4
    lm[1] = (0.44, 0.72); lm[2] = (0.40, 0.65)
    if "thumb" in extended:
        if thumb_dir == "up":
            lm[3] = (0.35, 0.57); lm[4] = (0.31, 0.48)
        else:
            lm[3] = (0.36, 0.72); lm[4] = (0.33, 0.82)
    else:
        lm[3] = (0.45, 0.62); lm[4] = (0.48, 0.60)
    if ok_sign:  # thumb tip and index tip touch
        lm[4] = (0.40, 0.44); lm[8] = (0.415, 0.45)
    return lm


CASES = [
    (make_hand({"thumb", "index", "middle", "ring", "pinky"}), "Open Palm"),
    (make_hand(set()), "Fist"),
    (make_hand({"thumb"}, "up"), "Thumbs Up"),
    (make_hand({"thumb"}, "down"), "Thumbs Down"),
    (make_hand({"index", "middle"}), "Victory"),
    (make_hand({"index"}), "Pointing Up"),
    (make_hand({"middle", "ring", "pinky"}, ok_sign=True), "OK Sign"),
    (make_hand({"index", "pinky"}), "Rock On"),
    (make_hand({"thumb", "pinky"}), "Call Me"),
    (make_hand({"thumb", "index", "pinky"}), "I Love You"),
    (make_hand({"index", "middle", "ring"}), "Three"),
    (make_hand({"index", "middle", "ring", "pinky"}), "Four Fingers"),
]

passed = 0
for lm, expected in CASES:
    name, emoji = classify_gesture(lm)
    ok = "PASS" if name == expected else "FAIL"
    passed += name == expected
    print(f"{ok}  expected: {expected:14s} got: {name:14s} {emoji}")
print(f"\n{passed}/{len(CASES)} tests passed")
