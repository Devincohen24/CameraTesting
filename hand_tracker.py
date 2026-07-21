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
  python hand_tracker.py --smoothing 0.7 # smoother but laggier tracking
  python hand_tracker.py --smoothing 0   # raw/unsmoothed landmarks

Optional: hand-to-MIDI chord mapper (see hand_chord_mapper.py)
  python hand_tracker.py --midi                    # right hand = root note,
                                                     # left hand shape = chord
                                                     # quality, fast motion = strum
  python hand_tracker.py --midi --chromatic         # 12-zone chromatic root instead of
                                                     # the default 7-zone diatonic scale
  python hand_tracker.py --midi --debounce-frames 6 # require more stable frames
                                                     # before accepting a change
"""

import argparse
import time
from collections import deque

import cv2
import mediapipe as mp

from hand_geometry import classify_finger_shape
from zone_utils import Debouncer

INDEX_FINGERTIP_ID = 8


class LandmarkSmoother:
    """Exponential moving average over each hand's landmark positions, keyed
    by handedness label, to damp per-frame detection jitter (the visible
    "shakiness" of the skeleton/fingertip/finger-count) without adding much
    lag. Mutates the landmark list in place so every downstream consumer
    (drawing, finger classification) sees the same smoothed pose.
    """

    def __init__(self, alpha=0.5):
        # Weight kept on the previous smoothed pose; higher = smoother but
        # laggier, 0 disables smoothing entirely.
        self.alpha = min(max(alpha, 0.0), 0.95)
        self._prev = {}

    def smooth(self, label, landmark_list):
        if self.alpha <= 0.0:
            return
        prev = self._prev.get(label)
        if prev is not None and len(prev) == len(landmark_list):
            a = self.alpha
            for lm, (px, py, pz) in zip(landmark_list, prev):
                lm.x = a * px + (1 - a) * lm.x
                lm.y = a * py + (1 - a) * lm.y
                lm.z = a * pz + (1 - a) * lm.z
        self._prev[label] = [(lm.x, lm.y, lm.z) for lm in landmark_list]

    def prune(self, seen_labels):
        """Drop state for hands no longer in frame, so a new physical hand
        that later takes the same label doesn't inherit stale smoothing."""
        for label in list(self._prev):
            if label not in seen_labels:
                del self._prev[label]


def count_raised_fingers(landmarks):
    """Count extended fingers using the same palm-relative, rotation-
    invariant classification the chord mapper uses (hand_geometry.
    classify_finger_shape), rather than a naive absolute "tip.y < pip.y"
    test - that check flickers constantly whenever the hand is tilted or
    rolled relative to the camera, which is most of the time in casual use.
    """
    return sum(classify_finger_shape(landmarks))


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
    parser.add_argument("--smoothing", type=float, default=0.5,
                        help="Landmark smoothing strength in [0, 0.95] to reduce jitter "
                             "in the skeleton/fingertip/finger count (0 disables; default 0.5).")
    parser.add_argument("--finger-debounce-frames", type=int, default=3,
                        help="Consecutive stable frames required before the displayed "
                             "finger count changes (default: 3).")
    parser.add_argument("--midi", action="store_true",
                        help="Enable the hand-to-chord MIDI mapper (right hand = root "
                             "note, left hand shape = chord quality, fast motion = strum).")
    parser.add_argument("--chromatic", action="store_true",
                        help="With --midi: use 12 chromatic root-note zones instead of "
                             "the default 7-zone diatonic scale.")
    parser.add_argument("--debounce-frames", type=int, default=4,
                        help="With --midi: consecutive stable frames required before "
                             "accepting a root/quality change (default: 4).")
    parser.add_argument("--inversion", action="store_true",
                        help="With --midi: left-hand wrist rotation selects chord "
                             "inversion (root/1st/2nd). Off by default.")
    parser.add_argument("--extension", action="store_true",
                        help="With --midi: left-hand thumb tuck/splay adds a 9th or 6th "
                             "on top of the chord quality. Off by default.")
    parser.add_argument("--splayed-extension", choices=["9th", "6th"], default="9th",
                        help="With --midi --extension: which extension a splayed thumb "
                             "adds (default: 9th).")
    parser.add_argument("--velocity", action="store_true",
                        help="With --midi: left/right wrist distance sets MIDI velocity "
                             "on strike and a continuous volume CC while held. Off by default.")
    parser.add_argument("--continuous", action="store_true",
                        help="With --midi: chord sounds continuously and re-strikes only "
                             "when root/quality/inversion/extension actually change, instead "
                             "of needing a strum to start it or a shape change to release it. "
                             "Off by default.")
    args = parser.parse_args()

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    chord_mapper = None
    midi_out = None
    if args.midi:
        # Imported lazily so plain hand tracking never requires mido/rtmidi.
        from hand_chord_mapper import HandChordMapper, MapperConfig, landmarks_from_mediapipe
        from midi_output import MidiOutput

        midi_out = MidiOutput(port_name="HandChordMapper")
        chord_mapper = HandChordMapper(
            MapperConfig(
                chromatic=args.chromatic,
                debounce_frames=args.debounce_frames,
                inversion_enabled=args.inversion,
                extension_enabled=args.extension,
                splayed_extension=args.splayed_extension,
                velocity_enabled=args.velocity,
                continuous_mode=args.continuous,
            ),
            midi_out=midi_out,
        )

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(
            f"Could not open camera index {args.camera}. "
            "Try a different --camera value or check that no other app is using it."
        )

    # Motion trail of the index fingertip (in pixel coordinates).
    trail = deque(maxlen=max(1, args.trail_length))
    # Which hand label the trail is currently glued to, so it tracks one
    # consistent physical hand instead of jumping whenever MediaPipe's
    # detection order swaps between hands frame to frame.
    trail_hand_label = None

    smoother = LandmarkSmoother(alpha=args.smoothing)
    finger_debouncers = {}

    # Simple FPS tracking.
    prev_time = time.time()
    fps = 0.0

    # Transient on-screen status for the chord mapper (--midi), e.g. the last
    # strum's chord or a release; chord_status_ttl counts down frames until it
    # clears itself.
    chord_status = ""
    chord_status_ttl = 0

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

            if chord_mapper is not None:
                for event in chord_mapper.process_frame(landmarks_from_mediapipe(results)):
                    if event["type"] == "note_on":
                        extras = []
                        if args.inversion:
                            extras.append(f"inv {event['inversion']}")
                        if args.extension and event["extension"]:
                            extras.append(f"+{event['extension']}")
                        if args.velocity:
                            extras.append(f"vel {event['velocity']}")
                        extra_text = f" [{', '.join(extras)}]" if extras else ""
                        label = "PLAYING" if args.continuous else "STRUM"
                        chord_status = (
                            f"{label}: {event['quality']} (root pc {event['root_pc']}, "
                            f"oct {event['octave']}) notes={event['notes']}{extra_text}"
                        )
                        chord_status_ttl = 45  # frames to keep the status flash visible
                    elif event["type"] == "note_off":
                        chord_status = f"released: {event['notes']}"
                        chord_status_ttl = 20

            if results.multi_hand_landmarks:
                handedness_list = results.multi_handedness or []
                seen_labels = set()
                hands_by_label = {}
                for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                    # Determine handedness label if available.
                    label = "Hand"
                    if idx < len(handedness_list):
                        label = handedness_list[idx].classification[0].label
                    # Disambiguate if two hands land on the same label so they
                    # don't overwrite each other's smoothing/debounce state.
                    while label in hands_by_label:
                        label = label + "'"
                    seen_labels.add(label)
                    hands_by_label[label] = hand_landmarks

                    # Damp per-frame jitter before drawing/classifying.
                    smoother.smooth(label, hand_landmarks.landmark)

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

                    raw_fingers = count_raised_fingers(hand_landmarks.landmark)
                    debouncer = finger_debouncers.get(label)
                    if debouncer is None:
                        debouncer = Debouncer(frames=args.finger_debounce_frames,
                                              initial=raw_fingers)
                        finger_debouncers[label] = debouncer
                    fingers = debouncer.update(raw_fingers)
                    cv2.putText(
                        frame, f"{label}: {fingers} fingers",
                        (cx - 30, cy - 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2,
                    )

                smoother.prune(seen_labels)
                for stale_label in list(finger_debouncers):
                    if stale_label not in seen_labels:
                        del finger_debouncers[stale_label]

                # Keep the trail glued to one physical hand (preferring
                # Right) instead of raw detection order, which can swap
                # between hands frame to frame and make the trail jump.
                if trail_hand_label not in hands_by_label:
                    preferred = "Right" if "Right" in hands_by_label else next(iter(hands_by_label))
                    if preferred != trail_hand_label:
                        trail.clear()
                    trail_hand_label = preferred
                trail_tip = hands_by_label[trail_hand_label].landmark[INDEX_FINGERTIP_ID]
                trail.append((int(trail_tip.x * w), int(trail_tip.y * h)))
            else:
                smoother.prune(set())
                finger_debouncers.clear()
                trail_hand_label = None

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
            help_text = "q/ESC: quit   c: clear trail"
            if chord_mapper is not None:
                help_text += "   (--midi active: right hand=root, left hand shape=chord)"
            cv2.putText(
                frame, help_text, (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1,
            )

            if chord_status_ttl > 0:
                cv2.putText(
                    frame, chord_status, (10, h - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2,
                )
                chord_status_ttl -= 1

            cv2.imshow("Hand Tracking", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # q or ESC
                break
            if key == ord("c"):
                trail.clear()

    if chord_mapper is not None:
        chord_mapper.close()   # release any still-sounding notes
        midi_out.close()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
