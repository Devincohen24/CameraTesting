"""Synthetic hand-landmark builders shared by the test modules.

These build plain objects with .x/.y/.z attributes - the same shape as a
MediaPipe Hands landmark - so the geometry/mapper code under test can be
exercised without a camera, MediaPipe, or MIDI hardware.
"""

import math


class LM:
    __slots__ = ("x", "y", "z")

    def __init__(self, x, y, z=0.0):
        self.x = x
        self.y = y
        self.z = z


# A realistic-proportioned, unrotated right-hand-shaped pose. MCPs are kept
# fixed between the extended/curled variants below (as on a real hand -
# curling a finger moves its pip/dip/tip, not its mcp).
WRIST = (0.50, 0.85)
MCP = {
    "index": (0.42, 0.62),
    "middle": (0.50, 0.60),
    "ring": (0.58, 0.62),
    "pinky": (0.65, 0.66),
}
THUMB_CMC = (0.38, 0.75)
THUMB_MCP = (0.34, 0.68)

EXTENDED = {
    "index": {"pip": (0.42, 0.50), "dip": (0.42, 0.42), "tip": (0.42, 0.35)},
    "middle": {"pip": (0.50, 0.47), "dip": (0.50, 0.38), "tip": (0.50, 0.30)},
    "ring": {"pip": (0.58, 0.49), "dip": (0.58, 0.41), "tip": (0.58, 0.34)},
    "pinky": {"pip": (0.65, 0.54), "dip": (0.65, 0.47), "tip": (0.65, 0.41)},
}
CURLED = {
    "index": {"pip": (0.44, 0.58), "dip": (0.46, 0.63), "tip": (0.46, 0.64)},
    "middle": {"pip": (0.52, 0.56), "dip": (0.54, 0.61), "tip": (0.54, 0.62)},
    "ring": {"pip": (0.59, 0.58), "dip": (0.60, 0.63), "tip": (0.60, 0.64)},
    "pinky": {"pip": (0.65, 0.62), "dip": (0.64, 0.66), "tip": (0.64, 0.67)},
}
THUMB_EXTENDED = {"ip": (0.28, 0.62), "tip": (0.22, 0.57)}
THUMB_CURLED = {"ip": (0.40, 0.66), "tip": (0.46, 0.64)}

_FINGER_LANDMARK_IDS = {
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}


def build_hand(thumb, index, middle, ring, pinky):
    """Build a 21-point landmark list for the given 5-bit shape
    (1 = extended, 0 = curled), in MediaPipe Hands landmark order."""
    bits = {"index": index, "middle": middle, "ring": ring, "pinky": pinky}
    pts = [None] * 21
    pts[0] = WRIST

    thumb_variant = THUMB_EXTENDED if thumb else THUMB_CURLED
    pts[1] = THUMB_CMC
    pts[2] = THUMB_MCP
    pts[3] = thumb_variant["ip"]
    pts[4] = thumb_variant["tip"]

    for finger, (mcp_i, pip_i, dip_i, tip_i) in _FINGER_LANDMARK_IDS.items():
        variant = EXTENDED[finger] if bits[finger] else CURLED[finger]
        pts[mcp_i] = MCP[finger]
        pts[pip_i] = variant["pip"]
        pts[dip_i] = variant["dip"]
        pts[tip_i] = variant["tip"]

    return [LM(x, y) for (x, y) in pts]


def rotate_hand(landmarks, angle_deg, pivot=None):
    """Rotate a full landmark list in-plane by angle_deg around `pivot`
    (defaults to the wrist), for testing rotation invariance."""
    if pivot is None:
        pivot = (landmarks[0].x, landmarks[0].y)
    theta = math.radians(angle_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    rotated = []
    for lm in landmarks:
        dx, dy = lm.x - pivot[0], lm.y - pivot[1]
        rx = dx * cos_t - dy * sin_t
        ry = dx * sin_t + dy * cos_t
        rotated.append(LM(pivot[0] + rx, pivot[1] + ry, lm.z))
    return rotated


def with_thumb(landmarks, thumb_mcp, thumb_tip):
    """Return a copy of `landmarks` with just the thumb mcp/tip overridden -
    used to test thumb-splay angle independent of the shape-code thumb bit
    (which is driven by distance from the palm center, not this angle)."""
    out = list(landmarks)
    out[2] = LM(*thumb_mcp)
    out[4] = LM(*thumb_tip)
    return out


def translate_hand(landmarks, dx, dy):
    """Rigidly shift a full landmark list, e.g. to simulate a strum motion."""
    return [LM(lm.x + dx, lm.y + dy, lm.z) for lm in landmarks]


def flat_hand_at(x, y):
    """A minimal 21-point landmark list with every point at (x, y), so
    palm_center() (average of wrist + middle mcp) resolves to exactly (x, y).
    Used for the right hand in mapper tests, where only palm position -
    not finger shape - matters.
    """
    return [LM(x, y) for _ in range(21)]


class FakeMidi:
    """In-memory stand-in for midi_output.MidiOutput, used to assert on the
    exact sequence of MIDI calls HandChordMapper makes without needing a
    real MIDI backend."""

    def __init__(self):
        self.events = []

    def note_on(self, note, velocity):
        self.events.append(("on", note, velocity))

    def note_off(self, note):
        self.events.append(("off", note))

    def control_change(self, control, value):
        self.events.append(("cc", control, value))
