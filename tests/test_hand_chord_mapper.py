from hand_chord_mapper import HandChordMapper, MapperConfig
from helpers import FakeMidi, build_hand, flat_hand_at, translate_hand

# Right hand held in root-zone 0 / middle octave band for the whole test
# suite -> root pitch class C (0), octave 4 with the default 3-band config.
RIGHT_HAND = flat_hand_at(0.05, 0.5)

STRUM_DX = 0.5  # rigid shift large enough to clear motion_trigger_threshold


def make_mapper(**overrides):
    settings = dict(
        debounce_frames=2,
        motion_trigger_threshold=1.0,
        trigger_refractory_seconds=0.05,
        zone_hysteresis_margin=0.0,
    )
    settings.update(overrides)
    midi = FakeMidi()
    return HandChordMapper(MapperConfig(**settings), midi_out=midi), midi


def test_root_quality_and_strum_trigger_end_to_end():
    mapper, midi = make_mapper()
    fist = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)

    # Two steady frames to satisfy debounce on root zone / octave band / shape.
    events1 = mapper.process_frame({"Left": fist, "Right": RIGHT_HAND}, timestamp=0.0)
    events2 = mapper.process_frame({"Left": fist, "Right": RIGHT_HAND}, timestamp=0.1)
    assert events1 == []
    assert events2 == []  # stable now, but no strum yet -> no note_on

    # A fast rigid translation of the left hand simulates the strum motion spike.
    strummed = translate_hand(fist, dx=STRUM_DX, dy=0.0)
    events3 = mapper.process_frame({"Left": strummed, "Right": RIGHT_HAND}, timestamp=0.11)

    assert len(events3) == 1
    assert events3[0] == {
        "type": "note_on", "notes": [60, 63, 67], "root_pc": 0,
        "quality": "minor", "octave": 4,
    }
    assert midi.events == [("on", 60, 100), ("on", 63, 100), ("on", 67, 100)]


def test_no_trigger_without_a_motion_spike():
    mapper, midi = make_mapper()
    fist = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)
    for i in range(5):
        events = mapper.process_frame({"Left": fist, "Right": RIGHT_HAND}, timestamp=i * 0.1)
        assert events == []
    assert midi.events == []


def test_shape_change_releases_the_chord_after_debounce():
    mapper, midi = make_mapper()
    fist = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)

    mapper.process_frame({"Left": fist, "Right": RIGHT_HAND}, timestamp=0.0)
    mapper.process_frame({"Left": fist, "Right": RIGHT_HAND}, timestamp=0.1)
    strummed = translate_hand(fist, dx=STRUM_DX, dy=0.0)
    mapper.process_frame({"Left": strummed, "Right": RIGHT_HAND}, timestamp=0.11)
    midi.events.clear()

    # Keep the hand at the post-strum position so only the shape changes -
    # an open hand held in the same spot the fist ended up at.
    open_hand_same_pos = translate_hand(
        build_hand(thumb=1, index=1, middle=1, ring=1, pinky=1), dx=STRUM_DX, dy=0.0)

    # First open-hand frame: still inside the debounce window, the stable
    # shape hasn't flipped yet -> chord keeps sounding.
    events_jitter = mapper.process_frame({"Left": open_hand_same_pos, "Right": RIGHT_HAND}, timestamp=0.20)
    assert events_jitter == []
    assert midi.events == []

    # Second consecutive open-hand frame: shape stabilizes to "open", which
    # no longer matches the shape that struck the chord -> release fires.
    events_release = mapper.process_frame({"Left": open_hand_same_pos, "Right": RIGHT_HAND}, timestamp=0.30)
    assert len(events_release) == 1
    assert events_release[0]["type"] == "note_off"
    assert sorted(events_release[0]["notes"]) == [60, 63, 67]
    assert midi.events == [("off", 60), ("off", 63), ("off", 67)]


def test_hand_leaving_frame_releases_immediately_without_debounce_delay():
    mapper, midi = make_mapper()
    fist = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)

    mapper.process_frame({"Left": fist, "Right": RIGHT_HAND}, timestamp=0.0)
    mapper.process_frame({"Left": fist, "Right": RIGHT_HAND}, timestamp=0.1)
    strummed = translate_hand(fist, dx=STRUM_DX, dy=0.0)
    mapper.process_frame({"Left": strummed, "Right": RIGHT_HAND}, timestamp=0.11)
    midi.events.clear()

    # Hand vanishes from the frame on the very next frame - no debounce
    # delay should be needed to release, unlike an ordinary shape change.
    events = mapper.process_frame({"Left": None, "Right": RIGHT_HAND}, timestamp=0.20)
    assert len(events) == 1
    assert events[0]["type"] == "note_off"
    assert midi.events == [("off", 60), ("off", 63), ("off", 67)]


def test_unrecognized_shape_holds_previous_quality():
    mapper, midi = make_mapper()
    fist = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)
    # Thumb + index only: not one of the SHAPE_TO_QUALITY entries.
    unrecognized = build_hand(thumb=1, index=1, middle=0, ring=0, pinky=0)

    mapper.process_frame({"Left": fist, "Right": RIGHT_HAND}, timestamp=0.0)
    mapper.process_frame({"Left": fist, "Right": RIGHT_HAND}, timestamp=0.1)
    assert mapper._current_quality == "minor"

    mapper.process_frame({"Left": unrecognized, "Right": RIGHT_HAND}, timestamp=0.2)
    mapper.process_frame({"Left": unrecognized, "Right": RIGHT_HAND}, timestamp=0.3)
    assert mapper._current_quality == "minor"


def test_no_note_on_before_root_zone_has_debounced():
    # With debounce_frames=1, a single frame is enough for the root zone to
    # stabilize, so a strum embedded in the very first frame pair should be
    # able to fire (regression check for the zone-not-yet-debounced case).
    mapper, midi = make_mapper(debounce_frames=1)
    fist = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)
    mapper.process_frame({"Left": fist, "Right": RIGHT_HAND}, timestamp=0.0)
    strummed = translate_hand(fist, dx=STRUM_DX, dy=0.0)
    events = mapper.process_frame({"Left": strummed, "Right": RIGHT_HAND}, timestamp=0.01)
    assert len(events) == 1
    assert events[0]["type"] == "note_on"
