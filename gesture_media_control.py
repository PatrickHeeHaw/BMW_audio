"""
Gesture Media Control
======================
Control Play/Pause and Volume using hand gestures, BMW-gesture-control style.

Gestures:
  - Fist (all four fingers curled)      -> Toggle Play/Pause
  - Pinch (thumb + index) getting wider -> Volume Up
  - Pinch (thumb + index) getting closer-> Volume Down
  - Open palm                            -> Neutral / idle (no action)

Dependencies:
    pip install opencv-python mediapipe pyautogui

Run:
    python gesture_media_control.py

Press 'q' to quit.
"""

import time
import math
from collections import deque

import cv2
import mediapipe as mp
import pyautogui

# Safety: don't let pyautogui pause between calls (we manage our own timing)
pyautogui.PAUSE = 0

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CAM_INDEX = 0                     # change if you have multiple webcams
FRAME_WIDTH = 960
FRAME_HEIGHT = 540

FIST_COOLDOWN = 1.2                # seconds between play/pause toggles
FIST_HOLD_FRAMES = 3                # consecutive frames required to confirm a fist
PINCH_SMOOTHING = 5                 # frames averaged for pinch distance
PINCH_CHANGE_THRESHOLD = 0.015      # normalized distance change to trigger a volume step
PINCH_STEP_COOLDOWN = 0.15          # seconds between successive volume steps

# Landmark indices (MediaPipe Hands)
WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP, INDEX_TIP = 6, 8
MIDDLE_MCP = 9
MIDDLE_PIP, MIDDLE_TIP = 10, 12
RING_PIP, RING_TIP = 14, 16
PINKY_PIP, PINKY_TIP = 18, 20

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


def fingers_folded(landmarks):
    """Return True if index/middle/ring/pinky are all curled (i.e. a fist)."""
    pairs = [(INDEX_TIP, INDEX_PIP), (MIDDLE_TIP, MIDDLE_PIP),
             (RING_TIP, RING_PIP), (PINKY_TIP, PINKY_PIP)]
    folded_count = 0
    for tip, pip in pairs:
        if landmarks[tip].y > landmarks[pip].y:  # tip below pip => curled
            folded_count += 1
    return folded_count == 4


def fingers_extended(landmarks):
    """Return True if index/middle/ring/pinky are all extended (open palm)."""
    pairs = [(INDEX_TIP, INDEX_PIP), (MIDDLE_TIP, MIDDLE_PIP),
             (RING_TIP, RING_PIP), (PINKY_TIP, PINKY_PIP)]
    extended_count = 0
    for tip, pip in pairs:
        if landmarks[tip].y < landmarks[pip].y:  # tip above pip => extended
            extended_count += 1
    return extended_count == 4


def normalized_pinch_distance(landmarks):
    """Distance between thumb tip and index tip, normalized by hand size
    (wrist -> middle_mcp) so it's roughly invariant to distance from camera."""
    thumb = landmarks[THUMB_TIP]
    index = landmarks[INDEX_TIP]
    wrist = landmarks[WRIST]
    middle_mcp = landmarks[MIDDLE_MCP]

    pinch_dist = math.hypot(thumb.x - index.x, thumb.y - index.y)
    scale = math.hypot(wrist.x - middle_mcp.x, wrist.y - middle_mcp.y)
    if scale < 1e-6:
        return 0.0
    return pinch_dist / scale


def main():
    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print("Could not open webcam. Check CAM_INDEX.")
        return

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    )

    fist_streak = 0
    last_toggle_time = 0.0
    last_volume_step_time = 0.0
    pinch_history = deque(maxlen=PINCH_SMOOTHING)
    smoothed_prev = None

    status_text = "Idle"
    is_playing = False  # just for on-screen display; actual player state is external

    print("Gesture Media Control running. Press 'q' in the video window to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)  # mirror for natural selfie-view control
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        now = time.time()
        status_text = "No hand detected"

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            landmarks = hand_landmarks.landmark

            mp_draw.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                mp_styles.get_default_hand_landmarks_style(),
                mp_styles.get_default_hand_connections_style(),
            )

            # --- Fist detection -> Play/Pause ---
            if fingers_folded(landmarks):
                fist_streak += 1
            else:
                fist_streak = 0

            if fist_streak >= FIST_HOLD_FRAMES and (now - last_toggle_time) > FIST_COOLDOWN:
                pyautogui.press("playpause")
                is_playing = not is_playing
                last_toggle_time = now
                fist_streak = 0
                status_text = "PLAY/PAUSE toggled"
            elif fingers_extended(landmarks):
                status_text = "Open palm (idle)"
                pinch_history.clear()
            else:
                # --- Pinch tracking -> Volume ---
                dist = normalized_pinch_distance(landmarks)
                pinch_history.append(dist)

                if len(pinch_history) == pinch_history.maxlen:
                    smoothed = sum(pinch_history) / len(pinch_history)

                    if smoothed_prev is not None and (now - last_volume_step_time) > PINCH_STEP_COOLDOWN:
                        delta = smoothed - smoothed_prev
                        if delta > PINCH_CHANGE_THRESHOLD:
                            pyautogui.press("volumeup")
                            status_text = "VOLUME UP"
                            last_volume_step_time = now
                        elif delta < -PINCH_CHANGE_THRESHOLD:
                            pyautogui.press("volumedown")
                            status_text = "VOLUME DOWN"
                            last_volume_step_time = now
                        else:
                            status_text = "Pinch held (adjusting...)"

                    smoothed_prev = smoothed

        # --- On-screen overlay ---
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (30, 30, 30), -1)
        cv2.putText(frame, f"Status: {status_text}", (10, 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, "Fist=Play/Pause  Pinch open/close=Volume  'q'=Quit",
                    (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (200, 200, 200), 1)

        cv2.imshow("Gesture Media Control", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    main()
