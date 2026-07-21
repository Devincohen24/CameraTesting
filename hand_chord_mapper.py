"""
hand_chord_mapper.py

HandChordMapper: turns one frame of two-hand landmark state (matching the
MediaPipe Hands output already used in hand_tracker.py) into MIDI chord
events - the layer between hand tracking and MIDI output.

This module implements the full mapping spec:

  - Right hand horizontal position -> root pitch class (diatonic or
    chromatic), vertical position -> octave band.
  - Left hand finger shape -> chord quality (chord_table.SHAPE_TO_QUALITY).
  - Left hand wrist rotation -> chord inversion (root/1st/2nd).
  - Left hand thumb tuck/splay -> adds a 9th or 6th on top of the quality.
  - A fast palm-motion spike on either hand -> note-on "strum" trigger.
  - Chord sustains while the left-hand shape persists; it releases (note-off)
    when that shape changes or the left hand leaves the frame.
  - Left/right wrist distance -> MIDI velocity on strike, and a continuous
    volume CC while the chord is held.

`continuous_mode` (off by default) replaces the strum-to-trigger /
shape-change-to-release model above with a continuously sounding chord: as
soon as both hands are present with a recognized shape, the chord starts
and keeps sounding, re-striking only when the resolved chord (root pitch
class, octave, quality, inversion, extension) actually changes - so moving
your hands is heard as the sound morphing live, with no strum needed to
start it and nothing to release it short of a hand leaving the frame.

Inversion, extension, and velocity are gated behind
`inversion_enabled` / `extension_enabled` / `velocity_enabled` in
MapperConfig, all **off by default**. This isn't just caution: turning any of
them on changes what a "held shape" or "held position" produces, so a
pass-1 setup (root + quality + trigger only, already validated end-to-end)
keeps behaving exactly as before unless a later pass explicitly opts in.

Two spec ambiguities, resolved here and worth knowing about:

1. Sustain/release: "chord stays held as long as the left-hand shape
   persists ... fully open hand (or hand leaving frame) sends note-off"
   while *also* mapping the open palm shape to a "major" chord in the
   lookup table. Reconciled as: releasing happens whenever the *stable*
   shape changes to anything different from the shape that struck the
   chord (which naturally covers "hand opens" and "hand leaves frame" as
   specific cases), while the lookup table still determines what quality an
   open palm produces on its *next* strum. A shape change never
   auto-retriggers a new chord by itself - per the spec, note-on only ever
   fires on a strum (motion spike).

2. Extension: "thumb tucked vs. splayed ... toggles adding a 9th or 6th" -
   which of the two is added isn't specified by a rule, so it's a config
   choice (`MapperConfig.splayed_extension`, default "9th") rather than
   something inferred per-chord.
"""

import math
import time
from dataclasses import dataclass, field

from chord_table import SHAPE_TO_QUALITY, apply_inversion, build_chord, scale_degree_to_pitch_class
from hand_geometry import (
    WRIST,
    classify_finger_shape,
    palm_center,
    thumb_splay_angle_deg,
    wrist_distance,
    wrist_rotation_angle_deg,
)
from zone_utils import Debouncer, HysteresisQuantizer, ThresholdHysteresis

HAND_LEFT = "Left"
HAND_RIGHT = "Right"


@dataclass
class MapperConfig:
    # Root-note mapping (right hand).
    chromatic: bool = False          # False: 7 diatonic zones, True: 12 chromatic zones
    scale_root_pc: int = 0           # 0 = C
    num_octave_bands: int = 3        # vertical bands for octave shift
    base_octave: int = 4             # octave assigned to the middle band

    # Debounce / hysteresis (shared by root zone, octave band, shape, and
    # the inversion/extension gestures below).
    debounce_frames: int = 4
    zone_hysteresis_margin: float = 0.03

    # Strum trigger.
    motion_trigger_threshold: float = 1.5   # normalized-units/sec palm speed
    trigger_refractory_seconds: float = 0.2

    # Continuous mode: replaces the strum trigger / shape-change release with
    # a continuously sounding chord that re-strikes only when the resolved
    # chord changes. Off by default - see module docstring.
    continuous_mode: bool = False

    # MIDI.
    default_velocity: int = 100      # used when velocity_enabled is False (or a wrist is missing)
    midi_channel: int = 0

    # Inversion (left-hand wrist rotation) - off by default, see module docstring.
    inversion_enabled: bool = False

    # Extension (left-hand thumb tuck/splay) - off by default, see module docstring.
    extension_enabled: bool = False
    splayed_extension: str = "9th"          # which EXTENSION_INTERVALS key a splayed thumb adds
    thumb_splay_threshold_deg: float = 45.0  # angle beyond which the thumb reads as "splayed"
    thumb_splay_hysteresis_deg: float = 8.0

    # Velocity / volume (left/right wrist distance) - off by default, see module docstring.
    velocity_enabled: bool = False
    velocity_distance_range: tuple = field(default_factory=lambda: (0.1, 0.6))  # normalized dist -> ramp
    velocity_midi_range: tuple = (40, 120)   # note-on velocity output range
    volume_cc_number: int = 7                # standard MIDI "channel volume" CC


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

        # Inversion: 3 zones (root/1st/2nd) over the circular wrist-rotation
        # angle. Extension: a binary tucked/splayed thumb-angle threshold.
        # Both are only *applied* when their config flag is set (see
        # _update_inversion/_update_extension), but are cheap to keep around
        # unconditionally.
        self._inversion_zone_q = HysteresisQuantizer(3, margin=self.config.zone_hysteresis_margin, circular=True)
        self._inversion_debounce = Debouncer(self.config.debounce_frames)
        self._splay_hysteresis = ThresholdHysteresis(
            self.config.thumb_splay_threshold_deg, margin=self.config.thumb_splay_hysteresis_deg)
        self._splay_debounce = Debouncer(self.config.debounce_frames)

        self._current_quality = None    # last recognized quality; holds across unrecognized shapes
        self._sounding_notes = []       # MIDI notes currently held
        self._sounding_shape = None     # debounced left-hand shape active when the chord was struck
        self._sounding_signature = None  # (root_pc, octave, quality, inversion, extension) - continuous_mode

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
        inversion = self._update_inversion(left)
        extension = self._update_extension(left)

        if self.config.continuous_mode:
            events.extend(self._continuous_step(
                left, right, root_pc, octave, stable_shape, inversion, extension))
        else:
            events.extend(self._maybe_release(left, stable_shape))

            if self._detect_strum(left, right, ts) and root_pc is not None and self._current_quality is not None:
                velocity = self._compute_velocity(left, right)
                events.extend(self._strike_chord(root_pc, octave, stable_shape, inversion, extension, velocity))

        events.extend(self._maybe_send_volume_cc(left, right))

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
        self._sounding_signature = None
        return [{"type": "note_off", "notes": notes}]

    # -- continuous mode (replaces strum trigger / shape-change release) --------------

    def _continuous_step(self, left, right, root_pc, octave, stable_shape, inversion, extension):
        """Keep a chord sounding continuously: strike as soon as both hands
        resolve to a full chord, re-strike only when the resolved chord
        (root/octave/quality/inversion/extension) actually changes, and
        release only once a hand needed to resolve it is missing."""
        should_sound = (
            left is not None and right is not None
            and root_pc is not None and self._current_quality is not None
        )
        if not should_sound:
            return self._release_all() if self._sounding_notes else []

        signature = (root_pc, octave, self._current_quality, inversion, extension)
        if self._sounding_notes and signature == self._sounding_signature:
            return []  # already sounding the current chord - nothing changed

        velocity = self._compute_velocity(left, right)
        return self._strike_chord(root_pc, octave, stable_shape, inversion, extension, velocity)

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

    def _strike_chord(self, root_pc, octave, stable_shape, inversion, extension, velocity):
        events = []
        if self._sounding_notes:
            events.extend(self._release_all())

        notes = build_chord(root_pc, self._current_quality, octave=octave, extension=extension)
        if self.config.inversion_enabled:
            notes = apply_inversion(notes, inversion)

        for note in notes:
            if self.midi_out is not None:
                self.midi_out.note_on(note, velocity=velocity)
        self._sounding_notes = notes
        self._sounding_shape = stable_shape
        self._sounding_signature = (root_pc, octave, self._current_quality, inversion, extension)

        events.append({
            "type": "note_on",
            "notes": notes,
            "root_pc": root_pc,
            "quality": self._current_quality,
            "octave": octave,
            "inversion": inversion if self.config.inversion_enabled else 0,
            "extension": extension,
            "velocity": velocity,
        })
        return events

    # -- inversion (left hand wrist rotation) ------------------------------------------

    def _update_inversion(self, left):
        """Returns the current stable inversion (0/1/2). Always 0 unless
        inversion_enabled and the left hand is present and has debounced."""
        if not self.config.inversion_enabled or not left:
            return 0
        angle = wrist_rotation_angle_deg(left)
        # Normalize (-180, 180] degrees to a circular [0, 1) domain.
        norm = ((angle + 180) % 360) / 360.0
        zone = self._inversion_debounce.update(self._inversion_zone_q.update(norm))
        return zone if zone is not None else 0

    # -- extension (left hand thumb tuck/splay) ----------------------------------------

    def _update_extension(self, left):
        """Returns the extension key to add (or None). Always None unless
        extension_enabled and the left hand is present and has debounced."""
        if not self.config.extension_enabled or not left:
            return None
        angle = thumb_splay_angle_deg(left)
        splayed_raw = self._splay_hysteresis.update(angle)
        stable_splayed = self._splay_debounce.update(splayed_raw)
        return self.config.splayed_extension if stable_splayed else None

    # -- velocity / volume (left/right wrist distance) ---------------------------------

    def _distance_ramp(self, left, right):
        """0.0-1.0 position of the current wrist distance within
        velocity_distance_range, clamped at both ends."""
        dist = wrist_distance(left, right)
        lo, hi = self.config.velocity_distance_range
        if hi <= lo:
            return 0.0
        return min(max((dist - lo) / (hi - lo), 0.0), 1.0)

    def _compute_velocity(self, left, right):
        if not self.config.velocity_enabled or not left or not right:
            return self.config.default_velocity
        t = self._distance_ramp(left, right)
        vlo, vhi = self.config.velocity_midi_range
        return int(round(vlo + t * (vhi - vlo)))

    def _maybe_send_volume_cc(self, left, right):
        if not self.config.velocity_enabled or not self._sounding_notes or not left or not right:
            return []
        t = self._distance_ramp(left, right)
        cc_value = int(round(t * 127))
        if self.midi_out is not None:
            self.midi_out.control_change(self.config.volume_cc_number, cc_value)
        return [{"type": "control_change", "control": self.config.volume_cc_number, "value": cc_value}]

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
