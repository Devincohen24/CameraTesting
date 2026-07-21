"""
zone_utils.py

Small, generic stateful helpers used to keep frame-by-frame classifications
(finger shapes, quantized zones, binary gestures) stable in the presence of
per-frame jitter:

- Debouncer: only accept a new value after it's been seen for N consecutive
  frames.
- HysteresisQuantizer: quantize a continuous value into zones, with a margin
  around each boundary so a value sitting near an edge doesn't flicker
  between two zones from frame to frame. Supports a `circular` mode for
  domains that wrap around (e.g. an angle normalized to [0, 1)).
- ThresholdHysteresis: a binary on/off version of the same idea, for a value
  that crosses a single threshold (e.g. tucked vs. splayed).

All of these are plain Python with no dependency on landmarks, MediaPipe, or
MIDI.
"""


def _wrapped_diff(a, b):
    """Shortest signed difference (a - b) on a circle of circumference 1.0,
    in (-0.5, 0.5]. E.g. _wrapped_diff(0.01, 0.99) == 0.02, not -0.98."""
    d = (a - b) % 1.0
    if d > 0.5:
        d -= 1.0
    return d


class Debouncer:
    """Requires `frames` consecutive identical readings before the "stable"
    value changes. Until that happens, `update()` keeps returning the
    previous stable value (or `initial` if nothing has stabilized yet).
    """

    def __init__(self, frames=4, initial=None):
        self.frames = max(1, frames)
        self.value = initial
        self._pending = None
        self._count = 0

    def update(self, raw_value):
        if raw_value == self._pending:
            self._count += 1
        else:
            self._pending = raw_value
            self._count = 1

        if self._count >= self.frames:
            self.value = self._pending
        return self.value

    def reset(self, value=None):
        self.value = value
        self._pending = None
        self._count = 0


class HysteresisQuantizer:
    """Quantizes a value in [0, 1) into `num_zones` integer zone indices.

    A value has to cross a zone boundary by more than `margin` before the
    reported zone changes, so a value sitting right at a boundary doesn't
    flicker between the two neighboring zones.

    `circular=True` treats the [0, 1) domain as a circle (0 and 1 are the
    same point), which is needed for angle-based zones (e.g. wrist rotation
    normalized from -180..180 degrees) so hysteresis doesn't break down for
    values that sit near the wrap-around point.
    """

    def __init__(self, num_zones, margin=0.03, initial_zone=None, circular=False):
        self.num_zones = max(1, num_zones)
        self.margin = margin
        self.circular = circular
        self._zone = initial_zone

    def update(self, value):
        if self.circular:
            value = value % 1.0
        else:
            value = min(max(value, 0.0), 0.999999)
        raw_zone = min(int(value * self.num_zones), self.num_zones - 1)

        if self._zone is None:
            self._zone = raw_zone
            return self._zone

        if raw_zone == self._zone:
            return self._zone

        boundary_lo = self._zone / self.num_zones
        boundary_hi = (self._zone + 1) / self.num_zones

        if self.circular:
            # How far `value` has moved past each boundary, in the forward
            # (increasing) direction, accounting for the 0/1 wrap-around.
            past_hi = _wrapped_diff(value, boundary_hi)
            past_lo = _wrapped_diff(value, boundary_lo)
            if past_hi > self.margin:
                self._zone = raw_zone
            elif past_lo < -self.margin:
                self._zone = raw_zone
            # else: within the hysteresis band around whichever boundary is
            # nearest - keep reporting the current zone.
        else:
            if raw_zone > self._zone and value > boundary_hi + self.margin:
                self._zone = raw_zone
            elif raw_zone < self._zone and value < boundary_lo - self.margin:
                self._zone = raw_zone
            # else: value is within the hysteresis band near the boundary -
            # keep reporting the current zone.

        return self._zone

    def reset(self, zone=None):
        self._zone = zone


class ThresholdHysteresis:
    """A binary on/off state with hysteresis around a single threshold, so a
    value oscillating right at the threshold doesn't flicker (e.g. a
    tucked/splayed thumb angle near the cutoff).
    """

    def __init__(self, threshold, margin=0.0, initial=False):
        self.threshold = threshold
        self.margin = margin
        self.state = initial

    def update(self, value):
        if self.state:
            if value < self.threshold - self.margin:
                self.state = False
        else:
            if value > self.threshold + self.margin:
                self.state = True
        return self.state

    def reset(self, state=False):
        self.state = state
