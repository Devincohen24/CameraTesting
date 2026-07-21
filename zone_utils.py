"""
zone_utils.py

Small, generic stateful helpers used to keep frame-by-frame classifications
(finger shapes, quantized zones) stable in the presence of per-frame jitter:

- Debouncer: only accept a new value after it's been seen for N consecutive
  frames.
- HysteresisQuantizer: quantize a continuous value into zones, with a margin
  around each boundary so a value sitting near an edge doesn't flicker
  between two zones from frame to frame.

Both are plain Python with no dependency on landmarks, MediaPipe, or MIDI.
"""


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
    """

    def __init__(self, num_zones, margin=0.03, initial_zone=None):
        self.num_zones = max(1, num_zones)
        self.margin = margin
        self._zone = initial_zone

    def update(self, value):
        value = min(max(value, 0.0), 0.999999)
        raw_zone = min(int(value * self.num_zones), self.num_zones - 1)

        if self._zone is None:
            self._zone = raw_zone
            return self._zone

        if raw_zone == self._zone:
            return self._zone

        boundary_lo = self._zone / self.num_zones
        boundary_hi = (self._zone + 1) / self.num_zones

        if raw_zone > self._zone and value > boundary_hi + self.margin:
            self._zone = raw_zone
        elif raw_zone < self._zone and value < boundary_lo - self.margin:
            self._zone = raw_zone
        # else: value is within the hysteresis band near the boundary -
        # keep reporting the current zone.

        return self._zone

    def reset(self, zone=None):
        self._zone = zone
