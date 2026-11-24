"""
Live hand and finger tracking with MediaPipe + OpenCV.

Run:   python hand_tracker.py
Quit:  press q in the video window

Needs hand_landmarker.task in the same folder as this script.
"""

import time
import math
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = Path(__file__).parent / "hand_landmarker.task"

# The 21 landmark indices MediaPipe returns for each hand:
#   0 wrist
#   1-4   thumb  (CMC, MCP, IP, TIP)
#   5-8   index  (MCP, PIP, DIP, TIP)
#   9-12  middle
#   13-16 ring
#   17-20 pinky
FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Pinky"]

# Pairs of landmarks to connect with lines (the "skeleton")
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # pinky + palm
]


def distance(a, b):
    """Distance between two landmarks (uses x and y only)."""
    return math.hypot(a.x - b.x, a.y - b.y)


def fingers_extended(landmarks):
    """
    Return a list of 5 booleans: is each finger straightened out?

    A finger counts as extended when its tip is farther from the wrist
    than its middle joint is. This works no matter how the hand is
    rotated. The thumb is compared against the base of the pinky
    instead, because it folds across the palm rather than toward the wrist.
    """
    wrist = landmarks[0]
    pinky_base = landmarks[17]

    thumb = distance(landmarks[4], pinky_base) > distance(landmarks[3], pinky_base)
    others = [
        distance(landmarks[tip], wrist) > distance(landmarks[tip - 2], wrist)
        for tip in [8, 12, 16, 20]
    ]
    return [thumb] + others


def hand_features(landmarks):
    """
    Extract a dict of features from hand landmarks for gesture classification.

    Keys:
      extended            – [thumb, index, middle, ring, pinky] booleans
      thumb_angle         – angle of thumb axis in degrees (MCP→tip vector)
      hand_angle          – angle of fist orientation in degrees (wrist→middle MCP);
                            -90 = fist pointing up (image coords, y increases downward)
      index_middle_spread – distance between index and middle fingertips normalized
                            by hand size; used to distinguish U (close) from V (spread)
    """
    extended = fingers_extended(landmarks)

    # Vector from thumb MCP (2) to thumb tip (4)
    mcp, tip = landmarks[2], landmarks[4]
    thumb_angle = math.degrees(math.atan2(tip.y - mcp.y, tip.x - mcp.x))

    # Vector from wrist (0) to middle finger MCP (9) — overall fist direction
    wrist, mid_mcp = landmarks[0], landmarks[9]
    hand_angle = math.degrees(math.atan2(mid_mcp.y - wrist.y, mid_mcp.x - wrist.x))

    hand_size = distance(wrist, mid_mcp)
    index_middle_spread = (
        distance(landmarks[8], landmarks[12]) / hand_size if hand_size > 0 else 0
    )
    # Spread across all four fingers: index tip to pinky tip.
    # Small when fingers are bunched together (C), larger when spread.
    outer_finger_spread = (
        distance(landmarks[8], landmarks[20]) / hand_size if hand_size > 0 else 0
    )
    thumb_index_gap = (
        distance(landmarks[4], landmarks[8]) / hand_size if hand_size > 0 else 0
    )
    # Angle of the index finger axis (MCP→tip). -90 = pointing straight up,
    # near 0 or ±180 = pointing sideways (curled forward as in C).
    idx_mcp, idx_tip = landmarks[5], landmarks[8]
    index_finger_angle = math.degrees(
        math.atan2(idx_tip.y - idx_mcp.y, idx_tip.x - idx_mcp.x)
    )

    # True when the thumb tip x sits between the index and middle fingertip x.
    # Used for K, where the thumb wedges between the two raised fingers.
    ix, mx, tx = landmarks[8].x, landmarks[12].x, landmarks[4].x
    thumb_between_index_middle = min(ix, mx) < tx < max(ix, mx)

    # Raw y values used for K and E comparisons.
    thumb_tip_y = landmarks[4].y
    index_mcp_y = landmarks[5].y
    index_tip_y = landmarks[8].y

    # Thumb tip x position relative to MCP knuckle pairs (used for T, N, M).
    tx = landmarks[4].x
    x5, x9, x13, x17 = (landmarks[5].x, landmarks[9].x,
                         landmarks[13].x, landmarks[17].x)
    thumb_at_index_middle = min(x5, x9)   < tx < max(x5, x9)
    thumb_at_middle_ring  = min(x9, x13)  < tx < max(x9, x13)
    thumb_at_ring_pinky   = min(x13, x17) < tx < max(x13, x17)

    return {
        "extended": extended,
        "thumb_angle": thumb_angle,
        "hand_angle": hand_angle,
        "index_middle_spread": index_middle_spread,
        "outer_finger_spread": outer_finger_spread,
        "thumb_index_gap": thumb_index_gap,
        "index_finger_angle": index_finger_angle,
        "thumb_between_index_middle": thumb_between_index_middle,
        "thumb_tip_y": thumb_tip_y,
        "index_mcp_y": index_mcp_y,
        "index_tip_y": index_tip_y,
        "thumb_at_index_middle": thumb_at_index_middle,
        "thumb_at_middle_ring": thumb_at_middle_ring,
        "thumb_at_ring_pinky": thumb_at_ring_pinky,
    }


def detect_asl(features, hand_label):
    """Return the detected ASL letter or None."""
    thumb, index, middle, ring, pinky = features["extended"]
    thumb_angle = features["thumb_angle"]
    hand_angle = features["hand_angle"]
    spread = features["index_middle_spread"]

    fist_pointing_up = -120 < hand_angle < -45

    # A: fist up, thumb pointing up alongside fist (not fully extended outward)
    if thumb and not index and not middle and not ring and not pinky:
        if hand_label == "Right":
            thumb_up = -85 < thumb_angle < -60
        else:
            thumb_up = -105 < thumb_angle < -80
        if fist_pointing_up and thumb_up:
            return "A"

    # B: four fingers straight up, thumb folded down
    if not thumb and index and middle and ring and pinky:
        if fist_pointing_up:
            return "B"

    # C: fist up, fingers curled sideways (index angle near horizontal, not up),
    # bunched together, with thumb forming the open gap of the C
    finger_curled_sideways = not (-120 < features["index_finger_angle"] < -45)
    if (fist_pointing_up
            and finger_curled_sideways
            and features["outer_finger_spread"] < 0.6
            and features["thumb_index_gap"] > 0.5):
        return "C"

    # D: only index finger up, all others down
    if not thumb and index and not middle and not ring and not pinky:
        if fist_pointing_up:
            return "D"

    # T: fist, thumb tip between index and middle MCP knuckles
    if not thumb and not index and not middle and not ring and not pinky:
        if fist_pointing_up and features["thumb_at_index_middle"]:
            return "T"

    # N: fist, thumb tip between middle and ring MCP knuckles
    if not thumb and not index and not middle and not ring and not pinky:
        if fist_pointing_up and features["thumb_at_middle_ring"]:
            return "N"

    # M: fist, thumb tip between ring and pinky MCP knuckles
    if not thumb and not index and not middle and not ring and not pinky:
        if fist_pointing_up and features["thumb_at_ring_pinky"]:
            return "M"

    # S: fist, thumb wrapped over fingers — tip in the middle section,
    # below the knuckles but above the curled fingertips.
    if not thumb and not index and not middle and not ring and not pinky:
        thumb_in_middle = (features["index_mcp_y"] < features["thumb_tip_y"]
                           < features["index_tip_y"])
        if fist_pointing_up and thumb_in_middle:
            return "S"

    # E: all fingers curled toward the camera (index angle pointing downward,
    # not sideways as in C/O), thumb tucked just below the fingertips.
    # Distinguished from M/N/T by the thumb being below — not between — fingers.
    if not thumb and not index and not middle and not ring and not pinky:
        fingers_curled_toward_camera = features["index_finger_angle"] > 20
        thumb_below_fingertips = features["thumb_tip_y"] > features["index_tip_y"]
        if fist_pointing_up and fingers_curled_toward_camera and thumb_below_fingertips:
            return "E"

    # F: only index finger up, all others down
    if not thumb and not index and middle and ring and pinky:
        if fist_pointing_up:
            return "F"

    # G: index and thumb extended, fingers pointing sideways in the frame
    if thumb and index and not middle and not ring and not pinky:
        index_pointing_sideways = (
            abs(features["index_finger_angle"]) < 45
            or abs(features["index_finger_angle"]) > 135
        )
        if index_pointing_sideways:
            return "G"

    # H: index and middle extended, pointing sideways in the frame
    if not thumb and index and middle and not ring and not pinky:
        index_pointing_sideways = (
            abs(features["index_finger_angle"]) < 45
            or abs(features["index_finger_angle"]) > 135
        )
        if index_pointing_sideways:
            return "H"

    # I: only pinky up, all others down
    if not thumb and not index and not middle and not ring and pinky:
        if fist_pointing_up:
            return "I"

    # K: like V but thumb also up and wedged between index and middle.
    # Thumb tip must be above the index MCP (landmark 5) so a low thumb
    # (below the knuckle line) still reads as V.
    if thumb and index and middle and not ring and not pinky:
        thumb_tip_above_index_base = features["thumb_tip_y"] < features["index_mcp_y"]
        if (fist_pointing_up
                and spread >= 0.4
                and features["thumb_between_index_middle"]
                and thumb_tip_above_index_base):
            return "K"

    # L: index up, thumb extended horizontally, others curled
    if thumb and index and not middle and not ring and not pinky:
        thumb_is_horizontal = (
            not (-120 < thumb_angle < -30) and not (30 < thumb_angle < 120)
        )
        if fist_pointing_up and thumb_is_horizontal:
            return "L"

    # O: same as C but thumb and fingers close together, closing the circle
    if (fist_pointing_up
            and finger_curled_sideways
            and features["outer_finger_spread"] < 0.6
            and features["thumb_index_gap"] < 0.3):
        return "O"

    # U: index + middle up close together (fingers touching), others down
    if not thumb and index and middle and not ring and not pinky:
        if fist_pointing_up and spread < 0.4:
            return "U"

    # V: index + middle up spread apart (peace sign), others down
    if not thumb and index and middle and not ring and not pinky:
        if fist_pointing_up and spread >= 0.4:
            return "V"

    # W: index + middle + ring up, thumb and pinky down
    if not thumb and index and middle and ring and not pinky:
        if fist_pointing_up:
            return "W"

    # Y: thumb and pinky extended out, middle fingers curled
    if thumb and not index and not middle and not ring and pinky:
        if fist_pointing_up:
            return "Y"

    return None


def draw_hand(frame, landmarks, label):
    """Draw the skeleton, joints, fingertips and a status label on the frame."""
    h, w, _ = frame.shape
    # Landmarks are normalized 0-1 from the unflipped frame; mirror x so
    # they align with the flipped display frame.
    points = [(int((1 - lm.x) * w), int(lm.y * h)) for lm in landmarks]

    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, points[a], points[b], (255, 255, 255), 2)

    for i, (x, y) in enumerate(points):
        if i in FINGER_TIPS:
            cv2.circle(frame, (x, y), 9, (0, 200, 255), -1)   # orange tips
        else:
            cv2.circle(frame, (x, y), 5, (0, 150, 0), -1)     # green joints

    # Estimated forearm: extend from wrist (0) in the direction opposite to
    # the wrist→middle-MCP axis. Uses mirrored pixel coords directly so no
    # angle transform is needed.
    wx, wy = points[0]
    mx, my = points[9]  # middle finger MCP
    dx, dy = wx - mx, wy - my  # vector pointing from hand toward forearm
    arm_len = math.hypot(dx, dy)
    if arm_len > 0:
        scale = 80 / arm_len
        fx, fy = int(wx + dx * scale), int(wy + dy * scale)
        cv2.line(frame, (wx, wy), (fx, fy), (180, 100, 0), 3)
    cv2.circle(frame, (wx, wy), 8, (180, 100, 0), -1)  # wrist/forearm node

    features = hand_features(landmarks)
    extended = features["extended"]
    up = [name for name, is_up in zip(FINGER_NAMES, extended) if is_up]
    letter = detect_asl(features, label)
    text = f"{label}: {sum(extended)} up  {' '.join(up)}  thumb={features['thumb_angle']:.0f} hand={features['hand_angle']:.0f} spread={features['outer_finger_spread']:.2f} idx={features['index_finger_angle']:.0f}"

    # Put the label just above the wrist
    wx, wy = points[0]
    cv2.putText(frame, text, (max(wx - 100, 10), min(wy + 40, h - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
    cv2.putText(frame, text, (max(wx - 100, 10), min(wy + 40, h - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    if letter:
        cv2.putText(frame, letter, (max(wx - 100, 10), min(wy + 80, h - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 0, 0), 8)
        cv2.putText(frame, letter, (max(wx - 100, 10), min(wy + 80, h - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 200, 255), 3)

    return letter


def main():
    if not MODEL_PATH.exists():
        raise SystemExit(
            f"Model file not found at {MODEL_PATH}\n"
            "Download hand_landmarker.task into this folder first."
        )

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit(
            "Couldn't open the webcam. Check System Settings > Privacy & "
            "Security > Camera and allow your Terminal or editor."
        )

    start = time.monotonic()
    last_timestamp = -1
    fps_time = time.monotonic()
    fps = 0.0

    # Letter buffer state
    HOLD_THRESHOLD = 20   # frames a sign must be held before it's committed
    letter_buffer = ""
    pending_letter = None
    hold_frames = 0
    committed = False     # True after committing; requires a gap before next commit

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Lost the camera feed.")
                break

            # Detect on the raw (unflipped) frame so MediaPipe's handedness
            # labels match anatomy, then mirror the display frame so the
            # user sees a mirror-like view.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            frame = cv2.flip(frame, 1)

            # VIDEO mode needs a strictly increasing timestamp in milliseconds
            timestamp = int((time.monotonic() - start) * 1000)
            if timestamp <= last_timestamp:
                timestamp = last_timestamp + 1
            last_timestamp = timestamp

            result = landmarker.detect_for_video(mp_image, timestamp)

            current_letter = None
            for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
                label = handedness[0].category_name  # "Left" or "Right"
                detected = draw_hand(frame, landmarks, label)
                if detected:
                    current_letter = detected

            # Debounce: commit a letter only after it has been held for
            # HOLD_THRESHOLD frames, then require a gap (None) before the
            # next letter can be committed.
            if current_letter == pending_letter and current_letter is not None:
                hold_frames += 1
                if hold_frames >= HOLD_THRESHOLD and not committed:
                    letter_buffer += current_letter
                    committed = True
            else:
                pending_letter = current_letter
                hold_frames = 0
                if current_letter is None:
                    committed = False

            # Letter buffer box at the top
            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0, 0), (w, 55), (30, 30, 30), -1)
            display_text = letter_buffer[-50:] if len(letter_buffer) > 50 else letter_buffer
            cv2.putText(frame, display_text, (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)

            # Frames-per-second counter (shifted below the buffer box)
            now = time.monotonic()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - fps_time, 1e-6))
            fps_time = now
            cv2.putText(frame, f"FPS: {fps:.0f}", (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            cv2.imshow("Hand Tracker (q=quit  backspace=delete)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == 8:  # backspace
                letter_buffer = letter_buffer[:-1]

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
