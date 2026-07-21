"""
chord_table.py

Pure data + pure functions for turning (root pitch class, chord quality,
octave, extension) into MIDI note numbers, and for turning a left-hand
finger-shape code into a chord quality name.

Nothing in this module touches hand landmarks, MediaPipe, or MIDI I/O -
it is deliberately kept as data + lookups so the musical mapping can be
edited or extended without touching any detection/geometry code.
"""

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Semitone offsets of each scale degree from the scale root, for the
# 7-zone diatonic mode. Default scale is major; swap this list (or pass a
# different scale_root_pc) to support other diatonic scales/keys.
MAJOR_SCALE_DEGREES = [0, 2, 4, 5, 7, 9, 11]

# Semitone intervals from the chord root that define each chord quality.
CHORD_INTERVALS = {
    "minor": [0, 3, 7],
    "major": [0, 4, 7],
    "sus2": [0, 2, 7],
    "sus4": [0, 5, 7],
    "dominant7": [0, 4, 7, 10],
    "major7": [0, 4, 7, 11],
    "diminished": [0, 3, 6],
}

# Extra interval added on top of a chord's base intervals when the left-hand
# thumb-extension gesture is active (wired up in a later pass; the table
# supports it now so detection logic can be added without touching this data).
EXTENSION_INTERVALS = {
    None: [],
    "9th": [14],
    "6th": [9],
}

# Left-hand 5-bit finger shape (thumb, index, middle, ring, pinky), where
# 1 = extended and 0 = curled, mapped to a chord quality. A shape not in this
# table is "unrecognized" and callers should hold the previously selected
# quality rather than treat it as silence.
SHAPE_TO_QUALITY = {
    (0, 0, 0, 0, 0): "minor",       # fist
    (1, 1, 1, 1, 1): "major",       # open palm
    (0, 1, 0, 0, 0): "sus2",        # index only
    (0, 1, 1, 0, 0): "sus4",        # index + middle
    (0, 1, 1, 1, 0): "dominant7",   # index + middle + ring
    (1, 0, 0, 0, 1): "major7",      # thumb + pinky only
    (1, 0, 0, 0, 0): "diminished",  # all curled except thumb
}


def scale_degree_to_pitch_class(zone_index, chromatic=False, scale_root_pc=0):
    """Map a quantized horizontal zone index to a pitch class (0-11).

    chromatic=False: `zone_index` is one of 7 diatonic scale-degree zones.
    chromatic=True:  `zone_index` is one of 12 semitone zones.
    """
    if chromatic:
        return (scale_root_pc + zone_index) % 12
    degrees = MAJOR_SCALE_DEGREES
    return (scale_root_pc + degrees[zone_index % len(degrees)]) % 12


def build_chord(root_pc, quality, octave=4, extension=None):
    """Build a MIDI note-number array for a chord.

    root_pc:   pitch class 0-11 (0 = C).
    quality:   a key in CHORD_INTERVALS (e.g. "minor", "dominant7").
    octave:    MIDI octave number; octave 4 puts middle C (pitch class 0) at
               note 60, matching the common C4=60 convention.
    extension: a key in EXTENSION_INTERVALS (None, "9th", "6th").
    """
    if quality not in CHORD_INTERVALS:
        raise KeyError(f"Unknown chord quality: {quality!r}")
    if extension not in EXTENSION_INTERVALS:
        raise KeyError(f"Unknown extension: {extension!r}")

    base_note = (octave + 1) * 12 + (root_pc % 12)
    intervals = CHORD_INTERVALS[quality] + EXTENSION_INTERVALS[extension]
    return [base_note + interval for interval in intervals]


def apply_inversion(notes, inversion):
    """Re-voice a chord's note array for the given inversion.

    inversion=0: root position (unchanged).
    inversion=1: first inversion - the lowest note moves up an octave.
    inversion=2: second inversion - the two lowest notes move up an octave.
    ...and so on; `inversion` is clamped to len(notes) - 1 so it never
    rotates a full cycle back to root position.
    """
    result = list(notes)
    steps = max(0, min(inversion, len(result) - 1))
    for _ in range(steps):
        lowest = result.pop(0)
        result.append(lowest + 12)
    return result
