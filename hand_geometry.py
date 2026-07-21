"""
hand_geometry.py

Pure landmark-geometry helpers, independent of MediaPipe/OpenCV/MIDI. Works
on any object exposing `.x` and `.y` attributes (normalized [0, 1] image
coordinates) - the same shape as a MediaPipe Hands landmark, and easy to
fake with a plain namedtuple in tests.

Landmark index layout matches the MediaPipe Hands topology already used in
hand_tracker.py (thumb, index, middle, ring, pinky order).
"""

import math

WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

# The four non-thumb fingers, in the shape-code order used throughout this
# project: thumb (handled separately), index, middle, ring, pinky.
_FINGER_JOINTS = [
    ("index", INDEX_MCP, INDEX_PIP, INDEX_TIP),
    ("middle", MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
    ("ring", RING_MCP, RING_PIP, RING_TIP),
    ("pinky", PINKY_MCP, PINKY_PIP, PINKY_TIP),
]


def _xy(landmark):
    return (landmark.x, landmark.y)


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def _normalize(vec):
    n = math.hypot(vec[0], vec[1])
    if n < 1e-9:
        return (0.0, 0.0)
    return (vec[0] / n, vec[1] / n)


def palm_center(landmarks):
    """Average of the wrist and middle-finger MCP, as specified for the
    right-hand root-note mapping. Returns (x, y) in normalized coordinates."""
    wrist = _xy(landmarks[WRIST])
    mid_mcp = _xy(landmarks[MIDDLE_MCP])
    return ((wrist[0] + mid_mcp[0]) / 2.0, (wrist[1] + mid_mcp[1]) / 2.0)


def _finger_extended(landmarks, mcp_id, pip_id, tip_id, palm_up, margin):
    """A finger is "extended" if its tip continues further outward along the
    palm's own up-axis than its pip joint does - measured relative to the
    palm (via vectors from the mcp), not via absolute screen y. This makes
    the test invariant to how the hand is rotated (rolled) in front of the
    camera, unlike a naive "tip.y < pip.y" check.
    """
    mcp = _xy(landmarks[mcp_id])
    pip = _xy(landmarks[pip_id])
    tip = _xy(landmarks[tip_id])
    tip_proj = _dot(_sub(tip, mcp), palm_up)
    pip_proj = _dot(_sub(pip, mcp), palm_up)
    return tip_proj > pip_proj + margin


def _thumb_extended(landmarks, factor):
    """The thumb curls *across* the palm rather than up along it, so it's
    classified by distance from the palm center instead of the up-axis
    projection used for the other fingers: extended when the tip is
    meaningfully farther from the palm center than the thumb's own MCP is.
    """
    palm_pts = [_xy(landmarks[i]) for i in (INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)]
    center = (sum(p[0] for p in palm_pts) / 4.0, sum(p[1] for p in palm_pts) / 4.0)
    tip = _xy(landmarks[THUMB_TIP])
    mcp = _xy(landmarks[THUMB_MCP])
    tip_dist = math.hypot(tip[0] - center[0], tip[1] - center[1])
    mcp_dist = math.hypot(mcp[0] - center[0], mcp[1] - center[1])
    return tip_dist > mcp_dist * factor


def classify_finger_shape(landmarks, extended_margin=0.0, thumb_factor=1.15):
    """Classify each of the 5 fingers as extended (1) or curled (0).

    Returns a 5-tuple (thumb, index, middle, ring, pinky) - the shape code
    used to look up chord quality in chord_table.SHAPE_TO_QUALITY.
    """
    wrist = _xy(landmarks[WRIST])
    mid_mcp = _xy(landmarks[MIDDLE_MCP])
    palm_up = _normalize(_sub(mid_mcp, wrist))

    thumb = 1 if _thumb_extended(landmarks, thumb_factor) else 0
    bits = [thumb]
    for _name, mcp_id, pip_id, tip_id in _FINGER_JOINTS:
        extended = _finger_extended(landmarks, mcp_id, pip_id, tip_id, palm_up, extended_margin)
        bits.append(1 if extended else 0)
    return tuple(bits)
