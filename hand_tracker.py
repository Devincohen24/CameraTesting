"""
hand_tracker.py

Connects to your webcam and tracks hand movement in real time using
MediaPipe Hands + OpenCV.

For each detected hand it:
  - draws the 21 hand landmarks and their connections
  - labels the hand as Left / Right
  - tracks the fingertip of the index finger and draws its recent motion trail
  - counts how many fingers are raised

Controls (while the window is focused):
  q or ESC  -> quit
  c         -> clear the motion trail

Run:
  python hand_tracker.py                 # default camera (index 0)
  python hand_tracker.py --camera 1      # pick a different camera
  python hand_tracker.py --max-hands 1   # track a single hand
"""

import argparse
import time
from collections import deque

import cv2
import mediapipe as mp

# MediaPipe landmark indices for the fingertips and the joints just below them.
# Order: thumb, index, middle, ring, pinky.
FINGERTIP_IDS = [4, 8, 12, 16, 20]
FINGER_PIP_IDS = [3, 6, 10, 14, 18]
INDEX_FINGERTIP_ID = 8


def count_raised_fingers(landmarks, handedness_label):
    """Estimate how many fingers are raised for a single hand.

    landmarks is the list of normalized landmarks for one hand.
    handedness_label is "Left" or "Right" (needed for the thumb test).
    """
    raised = 0

    # Thumb: compare x of tip vs the joint below it. The direction depends on
    # which hand it is (and the image is mirrored, see main()).
    tip = landmarks[FINGERTIP_IDS[0]]
    pip = landmarks[FINGER_PIP_IDS[0]]
    if handedness_label == "Right":
        if tip.x < pip.x:
            raised += 1
    else:
        if tip.x > pip.x:
            raised += 1

    # Other four fingers: tip is above (smaller y) the joint below it when raised.
    for tip_id, pip_id in zip(FINGERTIP_IDS[1:], FINGER_PIP_IDS[1:]):
        if landmarks[tip_id].y < landmarks[pip_id].y:
            raised += 1

    return raised


def main():
    parser = argparse.ArgumentParser(description="Track hand movement from a webcam.")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera index to open (default: 0).")
    parser.add_argument("--max-hands", type=int, default=2,
                        help="Maximum number of hands to track (default: 2).")
    parser.add_argument("--detection-confidence", type=float, default=0.6,
                        help="Minimum detection confidence (default: 0.6).")
    parser.add_argument("--tracking-confidence", type=float, default=0.5,
                        help="Minimum tracking confidence (default: 0.5).")
    parser.add_argument("--trail-length", type=int, default=48,
                        help="How many points of motion trail to keep (default: 48).")
    args = parser.parse_args()

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(
            f"Could not open camera index {args.camera}. "
            "Try a different --camera value or check that no other app is using it."
        )

    # Motion trail of the index fingertip (in pixel coordinates).
    trail = deque(maxlen=max(1, args.trail_length))

    # Simple FPS tracking.
    prev_time = time.time()
    fps = 0.0

    with mp_hands.Hands(
        model_complexity=1,
        max_num_hands=args.max_hands,
        min_detection_confidence=args.detection_confidence,
        min_tracking_confidence=args.tracking_confidence,
    ) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Failed to read a frame from the camera; stopping.")
                break

            # Mirror the frame so it behaves like a mirror (more intuitive),
            # then convert BGR -> RGB for MediaPipe.
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Marking the frame non-writeable lets MediaPipe avoid a copy.
            rgb.flags.writeable = False
            results = hands.process(rgb)
            rgb.flags.writeable = True

            if results.multi_hand_landmarks:
                handedness_list = results.multi_handedness or []
                for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                    # Determine handedness label if available.
                    label = "Hand"
                    if idx < len(handedness_list):
                        label = handedness_list[idx].classification[0].label

                    # Draw the skeleton.
                    mp_draw.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_styles.get_default_hand_landmarks_style(),
                        mp_styles.get_default_hand_connections_style(),
                    )

                    # Track the index fingertip in pixel space.
                    tip = hand_landmarks.landmark[INDEX_FINGERTIP_ID]
                    cx, cy = int(tip.x * w), int(tip.y * h)
                    cv2.circle(frame, (cx, cy), 8, (0, 255, 255), cv2.FILLED)

                    # Only trail the first hand's index finger to keep it clean.
                    if idx == 0:
                        trail.append((cx, cy))

                    fingers = count_raised_fingers(hand_landmarks.landmark, label)
                    cv2.putText(
                        frame, f"{label}: {fingers} fingers",
                        (cx - 30, cy - 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2,
                    )

            # Draw the motion trail with a fading thickness.
            for i in range(1, len(trail)):
                if trail[i - 1] is None or trail[i] is None:
                    continue
                thickness = max(1, int(6 * (i / len(trail))))
                cv2.line(frame, trail[i - 1], trail[i], (255, 0, 255), thickness)

            # FPS (smoothed).
            now = time.time()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)
            cv2.putText(
                frame, f"FPS: {fps:4.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
            )
            cv2.putText(
                frame, "q/ESC: quit   c: clear trail", (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1,
            )

            cv2.imshow("Hand Tracking", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # q or ESC
                break
            if key == ord("c"):
                trail.clear()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
