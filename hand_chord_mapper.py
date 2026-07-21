"""
hand_chord_mapper.py

HandChordMapper: turns one frame of two-hand landmark state (matching the
MediaPipe Hands output already used in hand_tracker.py) into MIDI chord
events - the layer between hand tracking and MIDI output.

Pass-1 scope (current): this first pass implements only what's needed for
root note + chord quality + strum trigger to work end-to-end:

  - Right hand horizontal position -> root pitch class (diatonic or
    chromatic), vertical position -> octave band.
  - Left hand finger shape -> chord quality (chord_table.SHAPE_TO_QUALITY).
  - A fast palm-motion spike on either hand -> note-on "strum" trigger.
  - Chord sustains while the left-hand shape persists; it releases (note-off)
    when that shape changes or the left hand leaves the frame.

Deferred to a later pass (config fields already reserved for them):
  - Left-hand wrist rotation -> chord inversion.
  - Left-hand thumb tuck/splay -> 9th/6th extension.
  - Left/right wrist distance -> velocity / volume CC.

Interpreting the spec's sustain/release rule: "chord stays held as long as
the left-hand shape persists ... fully open hand (or hand leaving frame)
sends note-off" while *also* mapping the open palm shape to a "major" chord
in the lookup table. Those two statements are reconciled here as: releasing
happens whenever the *stable* shape changes to anything different from the
shape that was active when the chord was struck (which naturally covers
"hand opens" and "hand leaves frame" as specific cases), while the lookup
table still determines what quality an open palm produces on its *next*
strum. A shape change never auto-retriggers a new chord by itself - per the
spec, note-on only ever fires on a strum (motion spike).
"""

import math
import time
from dataclasses import dataclass, field

from chord_table import SHAPE_TO_QUALITY, build_chord, scale_degree_to_pitch_class
from hand_geometry import WRIST, classify_finger_shape, palm_center
from zone_utils import Debouncer, HysteresisQuantizer

HAND_LEFT = "Left"
HAND_RIGHT = "Right"


@dataclass
class MapperConfig:
    # Root-note mapping (right hand).
    chromatic: bool = False          # False: 7 diatonic zones, True: 12 chromatic zones
    scale_root_pc: int = 0           # 0 = C
    num_octave_bands: int = 3        # vertical bands for octave shift
    base_octave: int = 4             # octave assigned to the middle band

    # Debounce / hysteresis (shared by root zone, octave band, and shape).
    debounce_frames: int = 4
    zone_hysteresis_margin: float = 0.03

    # Strum trigger.
    motion_trigger_threshold: float = 1.5   # normalized-units/sec palm speed
    trigger_refractory_seconds: float = 0.2

    # MIDI.
    default_velocity: int = 100      # fixed for pass 1; distance-based velocity is deferred
    midi_channel: int = 0

    # Reserved for later passes - not used yet.
    velocity_distance_range: tuple = field(default_factory=lambda: (0.1, 0.6))
    inversion_enabled: bool = False
    extension_enabled: bool = False


class HandChordMapper:
    """Consumes one frame of hand landmarks per hand, returns/sends the
    resulting MIDI events.

    Usage:
        mapper = HandChordMapper(MapperConfig(), midi_out=MidiOutput())
        ...
        events = mapper.process_frame({"Left": left_landmarks_or_None,
                                        "Right": right_landmarks_or_None})

    `midi_out`, if given, must provide note_on(note, velocity),
    note_off(note), and control_change(control, value) methods (see
    midi_output.MidiOutput; tests typically inject a simple recorder).
    """

    def __init__(self, config=None, midi_out=None):
        self.config = config or MapperConfig()
        self.midi_out = midi_out

        num_root_zones = 12 if self.config.chromatic else 7
        self._root_zone_q = HysteresisQuantizer(num_root_zones, margin=self.config.zone_hysteresis_margin)
        self._octave_band_q = HysteresisQuantizer(self.config.num_octave_bands, margin=self.config.zone_hysteresis_margin)
        self._root_zone_debounce = Debouncer(self.config.debounce_frames)
        self._octave_band_debounce = Debouncer(self.config.debounce_frames)
        self._shape_debounce = Debouncer(self.config.debounce_frames)

        self._current_quality = None    # last recognized quality; holds across unrecognized shapes
        self._sounding_notes = []       # MIDI notes currently held
        self._sounding_shape = None     # debounced left-hand shape active when the chord was struck

        self._prev_palm = {}            # hand label -> (x, y, z, timestamp)
        self._last_trigger_time = {}    # hand label -> timestamp of last accepted strum

    def process_frame(self, hands, timestamp=None):
        """hands: {"Left": landmarks_or_None, "Right": landmarks_or_None},
        where landmarks is a sequence of 21 objects with .x/.y (and
        optionally .z) attributes, indexed per the MediaPipe Hands layout.

        timestamp: seconds, monotonic-clock recommended. Defaults to
        time.monotonic(); pass explicit values in tests for determinism.

        Returns the list of event dicts emitted this frame (possibly empty).
        """
        ts = timestamp if timestamp is not None else time.monotonic()
        events = []

        right = hands.get(HAND_RIGHT)
        left = hands.get(HAND_LEFT)

        root_pc, octave = self._update_root_and_octave(right)
        stable_shape = self._update_quality(left)

        events.extend(self._maybe_release(left, stable_shape))

        if self._detect_strum(left, right, ts) and root_pc is not None and self._current_quality is not None:
            events.extend(self._strike_chord(root_pc, octave, stable_shape))

        return events

    # -- root / octave (right hand) ------------------------------------------------

    def _update_root_and_octave(self, right):
        if not right:
            return None, self.config.base_octave

        palm = palm_center(right)
        zone = self._root_zone_debounce.update(self._root_zone_q.update(palm[0]))
        band = self._octave_band_debounce.update(self._octave_band_q.update(palm[1]))

        # Debouncer.update() returns None until it has seen `debounce_frames`
        # consecutive matching readings - true for the first frame or two
        # after construction (or after the hand re-enters frame). Treat that
        # warm-up window as "no stable root yet" rather than quantizing None.
        if zone is None or band is None:
            return None, self.config.base_octave

        root_pc = scale_degree_to_pitch_class(
            zone, chromatic=self.config.chromatic, scale_root_pc=self.config.scale_root_pc)

        # y grows downward on screen; invert the band so moving the hand up
        # raises the octave. Centered so the middle band == base_octave.
        n = self.config.num_octave_bands
        octave = self.config.base_octave + (n - 1 - band) - (n - 1) // 2
        return root_pc, octave

    # -- chord quality (left hand shape) --------------------------------------------

    def _update_quality(self, left):
        if not left:
            return None
        raw_shape = classify_finger_shape(left)
        stable_shape = self._shape_debounce.update(raw_shape)
        quality = SHAPE_TO_QUALITY.get(stable_shape)
        if quality is not None:
            self._current_quality = quality
        # Unrecognized shape: hold the previously selected quality.
        return stable_shape

    # -- sustain / release ------------------------------------------------------------

    def _maybe_release(self, left, stable_shape):
        if not self._sounding_notes:
            return []
        if left is not None and stable_shape == self._sounding_shape:
            return []  # still holding the shape that struck this chord
        return self._release_all()

    def _release_all(self):
        notes = list(self._sounding_notes)
        for note in notes:
            if self.midi_out is not None:
                self.midi_out.note_off(note)
        self._sounding_notes = []
        self._sounding_shape = None
        return [{"type": "note_off", "notes": notes}]

    # -- strum trigger (motion spike) --------------------------------------------------

    def _detect_strum(self, left, right, ts):
        triggered = False
        for label, lm in ((HAND_LEFT, left), (HAND_RIGHT, right)):
            if lm is None:
                self._prev_palm.pop(label, None)
                continue
            x, y = palm_center(lm)
            z = getattr(lm[WRIST], "z", 0.0)
            prev = self._prev_palm.get(label)
            self._prev_palm[label] = (x, y, z, ts)
            if prev is None:
                continue
            dt = ts - prev[3]
            if dt <= 0:
                continue
            dx, dy, dz = x - prev[0], y - prev[1], z - prev[2]
            speed = math.sqrt(dx * dx + dy * dy + dz * dz) / dt
            last_trigger = self._last_trigger_time.get(label, float("-inf"))
            if speed > self.config.motion_trigger_threshold and (ts - last_trigger) > self.config.trigger_refractory_seconds:
                triggered = True
                self._last_trigger_time[label] = ts
        return triggered

    def _strike_chord(self, root_pc, octave, stable_shape):
        events = []
        if self._sounding_notes:
            events.extend(self._release_all())

        notes = build_chord(root_pc, self._current_quality, octave=octave)
        for note in notes:
            if self.midi_out is not None:
                self.midi_out.note_on(note, velocity=self.config.default_velocity)
        self._sounding_notes = notes
        self._sounding_shape = stable_shape

        events.append({
            "type": "note_on",
            "notes": notes,
            "root_pc": root_pc,
            "quality": self._current_quality,
            "octave": octave,
        })
        return events

    def close(self):
        """Release any currently sounding notes (call on shutdown)."""
        self._release_all()


def landmarks_from_mediapipe(results):
    """Adapt a MediaPipe Hands `results` object (from Hands().process()) into
    the {"Left": landmarks_or_None, "Right": landmarks_or_None} shape that
    HandChordMapper.process_frame() expects.
    """
    out = {HAND_LEFT: None, HAND_RIGHT: None}
    if not results.multi_hand_landmarks:
        return out
    handedness_list = results.multi_handedness or []
    for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
        if idx >= len(handedness_list):
            continue
        label = handedness_list[idx].classification[0].label
        if label in out:
            out[label] = hand_landmarks.landmark
    return out
