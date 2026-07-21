from hand_chord_mapper import HandChordMapper, MapperConfig
from helpers import FakeMidi, build_hand, flat_hand_at, rotate_hand, translate_hand, with_thumb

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
        # inversion/extension/velocity all default off/unused - see the new
        # opt-in tests below for those enabled.
        "inversion": 0, "extension": None, "velocity": 100,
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


# -- Opt-in features: inversion, extension, velocity/CC ------------------------------
# All default to disabled (see MapperConfig); these tests explicitly enable
# each one and confirm it changes exactly what it should, nothing else.


def test_inversion_disabled_by_default_is_root_position():
    mapper, midi = make_mapper()
    fist = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)
    rotated = rotate_hand(fist, 90)  # would be "first inversion" if enabled
    mapper.process_frame({"Left": rotated, "Right": RIGHT_HAND}, timestamp=0.0)
    mapper.process_frame({"Left": rotated, "Right": RIGHT_HAND}, timestamp=0.1)
    strummed = translate_hand(rotated, dx=STRUM_DX, dy=0.0)
    events = mapper.process_frame({"Left": strummed, "Right": RIGHT_HAND}, timestamp=0.11)
    assert events[0]["inversion"] == 0
    assert events[0]["notes"] == [60, 63, 67]


def test_inversion_enabled_reorders_notes_for_first_inversion():
    mapper, midi = make_mapper(inversion_enabled=True)
    fist = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)
    # Rotating the whole hand 90 degrees moves the wrist-rotation angle from
    # -90 (upright, root position) to ~0 (first-inversion zone), without
    # changing the recognized finger shape (rotation-invariant - see
    # test_hand_geometry.py::test_classification_is_rotation_invariant).
    rotated = rotate_hand(fist, 90)

    mapper.process_frame({"Left": rotated, "Right": RIGHT_HAND}, timestamp=0.0)
    mapper.process_frame({"Left": rotated, "Right": RIGHT_HAND}, timestamp=0.1)
    strummed = translate_hand(rotated, dx=STRUM_DX, dy=0.0)
    events = mapper.process_frame({"Left": strummed, "Right": RIGHT_HAND}, timestamp=0.11)

    assert len(events) == 1
    assert events[0]["quality"] == "minor"  # shape reading is unaffected by rotation
    assert events[0]["inversion"] == 1
    assert events[0]["notes"] == [63, 67, 72]  # [60,63,67] rotated to 1st inversion


def test_inversion_enabled_second_inversion():
    mapper, midi = make_mapper(inversion_enabled=True)
    fist = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)
    rotated = rotate_hand(fist, 210)  # wrist angle ~120 deg -> second-inversion zone

    mapper.process_frame({"Left": rotated, "Right": RIGHT_HAND}, timestamp=0.0)
    mapper.process_frame({"Left": rotated, "Right": RIGHT_HAND}, timestamp=0.1)
    strummed = translate_hand(rotated, dx=STRUM_DX, dy=0.0)
    events = mapper.process_frame({"Left": strummed, "Right": RIGHT_HAND}, timestamp=0.11)

    assert events[0]["inversion"] == 2
    assert events[0]["notes"] == [67, 72, 75]


def test_extension_disabled_by_default_adds_nothing():
    mapper, midi = make_mapper()
    fist = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)
    splayed = with_thumb(fist, thumb_mcp=(0.40, 0.70), thumb_tip=(0.63, 0.62))
    mapper.process_frame({"Left": splayed, "Right": RIGHT_HAND}, timestamp=0.0)
    mapper.process_frame({"Left": splayed, "Right": RIGHT_HAND}, timestamp=0.1)
    strummed = translate_hand(splayed, dx=STRUM_DX, dy=0.0)
    events = mapper.process_frame({"Left": strummed, "Right": RIGHT_HAND}, timestamp=0.11)
    assert events[0]["extension"] is None
    assert events[0]["notes"] == [60, 63, 67]


def test_extension_enabled_adds_ninth_when_thumb_splayed():
    mapper, midi = make_mapper(extension_enabled=True)
    fist = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)
    # Thumb pointing perpendicular to the wrist->index-mcp reference vector -
    # a wide splay angle (~90 deg) - while the shape-code thumb bit still
    # reads curled, so the base quality stays "minor".
    splayed = with_thumb(fist, thumb_mcp=(0.40, 0.70), thumb_tip=(0.63, 0.62))

    mapper.process_frame({"Left": splayed, "Right": RIGHT_HAND}, timestamp=0.0)
    mapper.process_frame({"Left": splayed, "Right": RIGHT_HAND}, timestamp=0.1)
    strummed = translate_hand(splayed, dx=STRUM_DX, dy=0.0)
    events = mapper.process_frame({"Left": strummed, "Right": RIGHT_HAND}, timestamp=0.11)

    assert len(events) == 1
    assert events[0]["quality"] == "minor"
    assert events[0]["extension"] == "9th"
    assert events[0]["notes"] == [60, 63, 67, 74]  # minor triad + a 9th (root + 14)


def test_extension_enabled_stays_none_when_thumb_tucked():
    mapper, midi = make_mapper(extension_enabled=True)
    fist = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)
    # Thumb pointing toward the index-mcp reference direction (~0 deg) -
    # tucked, while the shape-code thumb bit still reads curled ("minor").
    tucked = with_thumb(fist, thumb_mcp=(0.34, 0.68), thumb_tip=(0.3236, 0.6328))

    mapper.process_frame({"Left": tucked, "Right": RIGHT_HAND}, timestamp=0.0)
    mapper.process_frame({"Left": tucked, "Right": RIGHT_HAND}, timestamp=0.1)
    strummed = translate_hand(tucked, dx=STRUM_DX, dy=0.0)
    events = mapper.process_frame({"Left": strummed, "Right": RIGHT_HAND}, timestamp=0.11)

    assert events[0]["quality"] == "minor"
    assert events[0]["extension"] is None
    assert events[0]["notes"] == [60, 63, 67]


def test_splayed_extension_is_configurable_to_sixth():
    mapper, midi = make_mapper(extension_enabled=True, splayed_extension="6th")
    fist = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)
    splayed = with_thumb(fist, thumb_mcp=(0.40, 0.70), thumb_tip=(0.63, 0.62))

    mapper.process_frame({"Left": splayed, "Right": RIGHT_HAND}, timestamp=0.0)
    mapper.process_frame({"Left": splayed, "Right": RIGHT_HAND}, timestamp=0.1)
    strummed = translate_hand(splayed, dx=STRUM_DX, dy=0.0)
    events = mapper.process_frame({"Left": strummed, "Right": RIGHT_HAND}, timestamp=0.11)

    assert events[0]["extension"] == "6th"
    assert events[0]["notes"] == [60, 63, 67, 69]  # minor triad + a 6th (root + 9)


def test_velocity_disabled_by_default_uses_fixed_velocity():
    mapper, midi = make_mapper()
    fist = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)
    close_right = flat_hand_at(0.05, 0.5)
    mapper.process_frame({"Left": fist, "Right": close_right}, timestamp=0.0)
    mapper.process_frame({"Left": fist, "Right": close_right}, timestamp=0.1)
    strummed = translate_hand(fist, dx=STRUM_DX, dy=0.0)
    events = mapper.process_frame({"Left": strummed, "Right": close_right}, timestamp=0.11)
    assert events[0]["velocity"] == 100  # default_velocity, distance ignored


def test_velocity_enabled_scales_with_wrist_distance_minimum():
    mapper, midi = make_mapper(velocity_enabled=True)
    fist = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)
    # The strum translates the left wrist from (0.50, 0.85) to (1.00, 0.85);
    # this right hand sits close to that post-strum position.
    right = flat_hand_at(0.95, 0.85)  # wrist distance ~0.05 -> clamps to range minimum

    mapper.process_frame({"Left": fist, "Right": right}, timestamp=0.0)
    mapper.process_frame({"Left": fist, "Right": right}, timestamp=0.1)
    strummed = translate_hand(fist, dx=STRUM_DX, dy=0.0)
    events = mapper.process_frame({"Left": strummed, "Right": right}, timestamp=0.11)
    assert events[0]["velocity"] == 40  # velocity_midi_range minimum


def test_velocity_enabled_scales_with_wrist_distance_maximum():
    mapper, midi = make_mapper(velocity_enabled=True)
    fist = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)
    right = flat_hand_at(0.05, 0.85)  # wrist distance ~0.95 from the post-strum position -> clamps to range maximum

    mapper.process_frame({"Left": fist, "Right": right}, timestamp=0.0)
    mapper.process_frame({"Left": fist, "Right": right}, timestamp=0.1)
    strummed = translate_hand(fist, dx=STRUM_DX, dy=0.0)
    events = mapper.process_frame({"Left": strummed, "Right": right}, timestamp=0.11)
    assert events[0]["velocity"] == 120  # velocity_midi_range maximum


def test_volume_cc_sent_continuously_while_chord_is_held_when_enabled():
    mapper, midi = make_mapper(velocity_enabled=True)
    fist = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)
    right = flat_hand_at(0.95, 0.85)  # close to the post-strum left wrist position -> low CC value

    mapper.process_frame({"Left": fist, "Right": right}, timestamp=0.0)
    mapper.process_frame({"Left": fist, "Right": right}, timestamp=0.1)
    strummed = translate_hand(fist, dx=STRUM_DX, dy=0.0)
    mapper.process_frame({"Left": strummed, "Right": right}, timestamp=0.11)
    midi.events.clear()

    # No motion, same shape - chord keeps sounding, and a CC message should
    # be sent every frame the chord is held (not just on strike).
    events = mapper.process_frame({"Left": strummed, "Right": right}, timestamp=0.20)
    assert len(events) == 1
    assert events[0]["type"] == "control_change"
    assert events[0]["control"] == 7  # default volume_cc_number
    assert events[0]["value"] == 0    # distance at range minimum -> CC 0
    assert midi.events == [("cc", 7, 0)]


def test_no_volume_cc_when_velocity_disabled():
    mapper, midi = make_mapper()
    fist = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)
    right = flat_hand_at(0.55, 0.85)
    mapper.process_frame({"Left": fist, "Right": right}, timestamp=0.0)
    mapper.process_frame({"Left": fist, "Right": right}, timestamp=0.1)
    strummed = translate_hand(fist, dx=STRUM_DX, dy=0.0)
    mapper.process_frame({"Left": strummed, "Right": right}, timestamp=0.11)
    events = mapper.process_frame({"Left": strummed, "Right": right}, timestamp=0.20)
    assert events == []


# -- Continuous mode: no strum needed to start, no release on shape change ------------


def test_continuous_mode_sounds_as_soon_as_both_hands_resolve_no_strum_needed():
    mapper, midi = make_mapper(continuous_mode=True)
    fist = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)

    events1 = mapper.process_frame({"Left": fist, "Right": RIGHT_HAND}, timestamp=0.0)
    assert events1 == []  # shape not yet debounced (debounce_frames=2)

    # Second steady frame stabilizes the shape - the chord should start
    # sounding immediately, with no strum/motion spike at all.
    events2 = mapper.process_frame({"Left": fist, "Right": RIGHT_HAND}, timestamp=0.1)
    assert len(events2) == 1
    assert events2[0]["type"] == "note_on"
    assert events2[0]["notes"] == [60, 63, 67]
    assert midi.events == [("on", 60, 100), ("on", 63, 100), ("on", 67, 100)]


def test_continuous_mode_holds_steady_chord_without_retriggering():
    mapper, midi = make_mapper(continuous_mode=True)
    fist = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)
    mapper.process_frame({"Left": fist, "Right": RIGHT_HAND}, timestamp=0.0)
    mapper.process_frame({"Left": fist, "Right": RIGHT_HAND}, timestamp=0.1)
    midi.events.clear()

    # Same hand pose again - already sounding the current chord, so nothing
    # should re-fire (no repeated note_on spam every frame).
    events = mapper.process_frame({"Left": fist, "Right": RIGHT_HAND}, timestamp=0.2)
    assert events == []
    assert midi.events == []


def test_continuous_mode_retriggers_when_the_shape_changes_no_debounce_gap_needed():
    mapper, midi = make_mapper(continuous_mode=True)
    fist = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)
    mapper.process_frame({"Left": fist, "Right": RIGHT_HAND}, timestamp=0.0)
    mapper.process_frame({"Left": fist, "Right": RIGHT_HAND}, timestamp=0.1)
    midi.events.clear()

    open_hand = build_hand(thumb=1, index=1, middle=1, ring=1, pinky=1)
    mapper.process_frame({"Left": open_hand, "Right": RIGHT_HAND}, timestamp=0.2)
    events = mapper.process_frame({"Left": open_hand, "Right": RIGHT_HAND}, timestamp=0.3)

    # Old chord released, new "major" chord struck immediately (as a single
    # process_frame() call) - no strum, and the sound never goes silent in
    # between since the release and the new strike happen back to back.
    assert len(events) == 2
    assert events[0]["type"] == "note_off"
    assert events[1]["type"] == "note_on"
    assert events[1]["quality"] == "major"
    assert events[1]["notes"] == [60, 64, 67]
    assert midi.events == [
        ("off", 60), ("off", 63), ("off", 67),
        ("on", 60, 100), ("on", 64, 100), ("on", 67, 100),
    ]


def test_continuous_mode_retriggers_when_root_moves_to_a_new_zone():
    mapper, midi = make_mapper(continuous_mode=True)
    fist = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)
    mapper.process_frame({"Left": fist, "Right": RIGHT_HAND}, timestamp=0.0)
    mapper.process_frame({"Left": fist, "Right": RIGHT_HAND}, timestamp=0.1)
    midi.events.clear()

    # Move the right hand horizontally into a different root zone; shape
    # stays a fist, so only the root should change.
    moved_right = flat_hand_at(0.9, 0.5)
    mapper.process_frame({"Left": fist, "Right": moved_right}, timestamp=0.2)
    events = mapper.process_frame({"Left": fist, "Right": moved_right}, timestamp=0.3)

    assert len(events) == 2
    assert events[0]["type"] == "note_off"
    assert events[1]["type"] == "note_on"
    assert events[1]["quality"] == "minor"
    assert events[1]["root_pc"] != 0
    assert midi.events[-3][0] == "on"


def test_continuous_mode_releases_when_left_hand_leaves_frame():
    mapper, midi = make_mapper(continuous_mode=True)
    fist = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)
    mapper.process_frame({"Left": fist, "Right": RIGHT_HAND}, timestamp=0.0)
    mapper.process_frame({"Left": fist, "Right": RIGHT_HAND}, timestamp=0.1)
    midi.events.clear()

    events = mapper.process_frame({"Left": None, "Right": RIGHT_HAND}, timestamp=0.2)
    assert len(events) == 1
    assert events[0]["type"] == "note_off"
    assert midi.events == [("off", 60), ("off", 63), ("off", 67)]


def test_continuous_mode_no_sound_without_a_recognized_shape_yet():
    mapper, midi = make_mapper(continuous_mode=True)
    unrecognized = build_hand(thumb=1, index=1, middle=0, ring=0, pinky=0)
    events1 = mapper.process_frame({"Left": unrecognized, "Right": RIGHT_HAND}, timestamp=0.0)
    events2 = mapper.process_frame({"Left": unrecognized, "Right": RIGHT_HAND}, timestamp=0.1)
    assert events1 == []
    assert events2 == []
    assert midi.events == []
