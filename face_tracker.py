"""
face_tracker.py

Connects to your webcam, tracks facial movement with MediaPipe Face Mesh
(468 landmarks), and estimates your emotion from facial geometry.

The emotion estimate is a lightweight heuristic computed from a few facial
measurements (smile curve, mouth width, mouth openness, eyebrow raise, eye
openness). Because every face is shaped differently, it works *much* better
after you calibrate a neutral face:

  1. Run the program.
  2. Relax your face into a neutral expression looking at the camera.
  3. Press  n  to capture that as your baseline.
  4. Now expressions are measured relative to your own resting face.

Detected emotions: Neutral, Happy, Sad, Surprised, Angry.

Controls (while the window is focused):
  q or ESC  -> quit
  n         -> capture current face as the neutral baseline (calibrate)
  m         -> toggle the full face-mesh overlay on/off

Run:
  python face_tracker.py
  python face_tracker.py --camera 1
"""

import argparse
import math
import time

import cv2
import mediapipe as mp

# --- MediaPipe Face Mesh landmark indices we measure from ---------------------
# (See the Face Mesh landmark map for the full 468-point layout.)
CHIN = 152
FOREHEAD = 10
FACE_LEFT = 234
FACE_RIGHT = 454

LIP_TOP = 13          # inner upper lip
LIP_BOTTOM = 14       # inner lower lip
MOUTH_LEFT = 61       # left mouth corner
MOUTH_RIGHT = 291     # right mouth corner

LEFT_BROW = 105       # mid of left eyebrow
RIGHT_BROW = 334      # mid of right eyebrow

LEFT_EYE_TOP = 159
LEFT_EYE_BOTTOM = 145
LEFT_EYE_OUTER = 33
LEFT_EYE_INNER = 133

RIGHT_EYE_TOP = 386
RIGHT_EYE_BOTTOM = 374
RIGHT_EYE_INNER = 362
RIGHT_EYE_OUTER = 263


def _px(landmark, w, h):
    """Convert a normalized landmark to (x, y) pixel coordinates."""
    return (landmark.x * w, landmark.y * h)


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def measure_face(landmarks, w, h):
    """Compute scale-invariant facial measurements for one face.

    Returns a dict of features, each normalized by face size so the numbers
    don't change as you move closer to or farther from the camera.
    """
    p = {i: _px(landmarks[i], w, h) for i in (
        CHIN, FOREHEAD, FACE_LEFT, FACE_RIGHT, LIP_TOP, LIP_BOTTOM,
        MOUTH_LEFT, MOUTH_RIGHT, LEFT_BROW, RIGHT_BROW,
        LEFT_EYE_TOP, LEFT_EYE_BOTTOM, LEFT_EYE_OUTER, LEFT_EYE_INNER,
        RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM, RIGHT_EYE_INNER, RIGHT_EYE_OUTER,
    )}

    face_h = _dist(p[FOREHEAD], p[CHIN]) or 1.0
    face_w = _dist(p[FACE_LEFT], p[FACE_RIGHT]) or 1.0

    # Smile curve: are the mouth corners higher (smaller y) than the mouth
    # center? Positive => corners lifted (smile); negative => corners down (frown).
    mouth_center_y = (p[LIP_TOP][1] + p[LIP_BOTTOM][1]) / 2.0
    corner_avg_y = (p[MOUTH_LEFT][1] + p[MOUTH_RIGHT][1]) / 2.0
    smile_curve = (mouth_center_y - corner_avg_y) / face_h

    mouth_width = _dist(p[MOUTH_LEFT], p[MOUTH_RIGHT]) / face_w
    mouth_open = _dist(p[LIP_TOP], p[LIP_BOTTOM]) / face_h

    brow_raise = (
        _dist(p[LEFT_BROW], p[LEFT_EYE_TOP]) +
        _dist(p[RIGHT_BROW], p[RIGHT_EYE_TOP])
    ) / (2.0 * face_h)

    # Eye openness (eye-aspect-ratio style): vertical opening over eye width.
    left_ear = _dist(p[LEFT_EYE_TOP], p[LEFT_EYE_BOTTOM]) / (
        _dist(p[LEFT_EYE_OUTER], p[LEFT_EYE_INNER]) or 1.0)
    right_ear = _dist(p[RIGHT_EYE_TOP], p[RIGHT_EYE_BOTTOM]) / (
        _dist(p[RIGHT_EYE_INNER], p[RIGHT_EYE_OUTER]) or 1.0)
    eye_open = (left_ear + right_ear) / 2.0

    return {
        "smile_curve": smile_curve,
        "mouth_width": mouth_width,
        "mouth_open": mouth_open,
        "brow_raise": brow_raise,
        "eye_open": eye_open,
    }


def classify_emotion(feat, base):
    """Map facial features to an emotion label.

    feat  = current measurements (from measure_face)
    base  = neutral-baseline measurements, or None if not calibrated yet.
            When None we fall back to rough absolute defaults.
    """
    if base is None:
        # Uncalibrated defaults. Press 'n' for far better accuracy.
        base = {
            "smile_curve": 0.02,
            "mouth_width": 0.42,
            "mouth_open": 0.03,
            "brow_raise": 0.11,
            "eye_open": 0.28,
        }

    d_smile = feat["smile_curve"] - base["smile_curve"]
    d_width = feat["mouth_width"] - base["mouth_width"]
    d_open = feat["mouth_open"] - base["mouth_open"]
    d_brow = feat["brow_raise"] - base["brow_raise"]
    d_eye = feat["eye_open"] - base["eye_open"]

    # Thresholds (deltas from neutral). Tuned to be forgiving.
    # Order matters: stronger/cleaner signals are checked first.

    # Surprise: jaw drops and/or brows + eyes shoot up.
    if d_open > 0.045 and (d_brow > 0.012 or d_eye > 0.05):
        return "Surprised"

    # Happy: corners lift and/or mouth widens.
    if d_smile > 0.012 or d_width > 0.05:
        return "Happy"

    # Angry: brows pulled down/in, mouth not smiling.
    if d_brow < -0.012 and d_smile < 0.005:
        return "Angry"

    # Sad: corners pull down, eyes not widened.
    if d_smile < -0.012 and d_eye < 0.04:
        return "Sad"

    return "Neutral"


EMOTION_COLORS = {
    "Neutral": (200, 200, 200),
    "Happy": (0, 220, 0),
    "Sad": (220, 130, 0),
    "Surprised": (0, 215, 255),
    "Angry": (0, 0, 230),
}


def main():
    parser = argparse.ArgumentParser(
        description="Track facial movement and estimate emotion from a webcam.")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera index to open (default: 0).")
    parser.add_argument("--detection-confidence", type=float, default=0.6,
                        help="Minimum detection confidence (default: 0.6).")
    parser.add_argument("--tracking-confidence", type=float, default=0.5,
                        help="Minimum tracking confidence (default: 0.5).")
    args = parser.parse_args()

    mp_face = mp.solutions.face_mesh
    mp_draw = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(
            f"Could not open camera index {args.camera}. "
            "Try a different --camera value or check that no other app is using it."
        )

    baseline = None        # neutral calibration, set by pressing 'n'
    show_mesh = True       # toggle the full mesh overlay with 'm'
    smoothed = None        # holds smoothed feature values to reduce jitter

    prev_time = time.time()
    fps = 0.0

    with mp_face.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=args.detection_confidence,
        min_tracking_confidence=args.tracking_confidence,
    ) as face_mesh:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Failed to read a frame from the camera; stopping.")
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            rgb.flags.writeable = False
            results = face_mesh.process(rgb)
            rgb.flags.writeable = True

            emotion = "No face"
            feat = None

            if results.multi_face_landmarks:
                face_landmarks = results.multi_face_landmarks[0]
                lm = face_landmarks.landmark

                if show_mesh:
                    mp_draw.draw_landmarks(
                        image=frame,
                        landmark_list=face_landmarks,
                        connections=mp_face.FACEMESH_TESSELATION,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=mp_styles
                        .get_default_face_mesh_tesselation_style(),
                    )
                # Always draw the contours (eyes, brows, lips) so movement reads clearly.
                mp_draw.draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=mp_face.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_styles
                    .get_default_face_mesh_contours_style(),
                )

                feat = measure_face(lm, w, h)

                # Exponential smoothing to keep the label from flickering.
                if smoothed is None:
                    smoothed = dict(feat)
                else:
                    for k in feat:
                        smoothed[k] = 0.6 * smoothed[k] + 0.4 * feat[k]

                emotion = classify_emotion(smoothed, baseline)

            # --- HUD --------------------------------------------------------
            color = EMOTION_COLORS.get(emotion, (255, 255, 255))
            cv2.putText(frame, f"Emotion: {emotion}", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

            cal = "calibrated" if baseline is not None else "press 'n' to calibrate neutral"
            cv2.putText(frame, cal, (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 0) if baseline is not None else (0, 200, 255), 1)

            now = time.time()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)
            cv2.putText(frame, f"FPS: {fps:4.1f}", (w - 130, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, "q/ESC: quit   n: calibrate   m: toggle mesh",
                        (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (200, 200, 200), 1)

            cv2.imshow("Face Tracking + Emotion", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("n") and feat is not None:
                baseline = dict(smoothed) if smoothed is not None else dict(feat)
                print("Calibrated neutral baseline.")
            if key == ord("m"):
                show_mesh = not show_mesh

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
