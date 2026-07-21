import pytest

from chord_table import (
    SHAPE_TO_QUALITY,
    apply_inversion,
    build_chord,
    scale_degree_to_pitch_class,
)


@pytest.mark.parametrize("shape,quality", [
    ((0, 0, 0, 0, 0), "minor"),
    ((1, 1, 1, 1, 1), "major"),
    ((0, 1, 0, 0, 0), "sus2"),
    ((0, 1, 1, 0, 0), "sus4"),
    ((0, 1, 1, 1, 0), "dominant7"),
    ((1, 0, 0, 0, 1), "major7"),
    ((1, 0, 0, 0, 0), "diminished"),
])
def test_shape_to_quality_lookup(shape, quality):
    assert SHAPE_TO_QUALITY[shape] == quality


def test_unrecognized_shape_not_in_table():
    assert (1, 1, 0, 0, 0) not in SHAPE_TO_QUALITY
    assert SHAPE_TO_QUALITY.get((1, 1, 0, 0, 0)) is None


def test_build_chord_c_major_at_middle_c():
    assert build_chord(root_pc=0, quality="major", octave=4) == [60, 64, 67]


def test_build_chord_a_minor():
    assert build_chord(root_pc=9, quality="minor", octave=4) == [69, 72, 76]


def test_build_chord_dominant7_has_four_notes():
    notes = build_chord(root_pc=7, quality="dominant7", octave=3)
    assert notes == [55, 59, 62, 65]


def test_build_chord_extension_adds_a_note():
    triad = build_chord(root_pc=0, quality="major", octave=4)
    with_ninth = build_chord(root_pc=0, quality="major", octave=4, extension="9th")
    assert with_ninth == triad + [triad[0] + 14]


def test_build_chord_unknown_quality_raises():
    with pytest.raises(KeyError):
        build_chord(0, "not-a-quality")


def test_build_chord_unknown_extension_raises():
    with pytest.raises(KeyError):
        build_chord(0, "major", extension="11th")


def test_scale_degree_diatonic_matches_c_major():
    pcs = [scale_degree_to_pitch_class(i, chromatic=False) for i in range(7)]
    assert pcs == [0, 2, 4, 5, 7, 9, 11]  # C D E F G A B


def test_scale_degree_chromatic_is_identity():
    pcs = [scale_degree_to_pitch_class(i, chromatic=True) for i in range(12)]
    assert pcs == list(range(12))


def test_scale_degree_root_shift():
    # Root shifted to G (pc=7): the first diatonic zone is G itself.
    assert scale_degree_to_pitch_class(0, chromatic=False, scale_root_pc=7) == 7


def test_apply_inversion_root_position_is_unchanged():
    triad = build_chord(root_pc=0, quality="major", octave=4)
    assert apply_inversion(triad, 0) == triad


def test_apply_inversion_first_moves_lowest_note_up_an_octave():
    triad = build_chord(root_pc=0, quality="major", octave=4)  # [60, 64, 67]
    assert apply_inversion(triad, 1) == [64, 67, 72]


def test_apply_inversion_second_moves_two_lowest_notes_up():
    triad = build_chord(root_pc=0, quality="major", octave=4)  # [60, 64, 67]
    assert apply_inversion(triad, 2) == [67, 72, 76]


def test_apply_inversion_on_a_four_note_chord():
    dom7 = build_chord(root_pc=7, quality="dominant7", octave=3)  # [55, 59, 62, 65]
    assert apply_inversion(dom7, 1) == [59, 62, 65, 67]


def test_apply_inversion_clamps_beyond_chord_size():
    triad = build_chord(root_pc=0, quality="major", octave=4)
    # A triad only has 3 possible inversions (0, 1, 2) - anything higher
    # clamps to the last one rather than wrapping back to root position.
    assert apply_inversion(triad, 5) == apply_inversion(triad, 2)


def test_apply_inversion_does_not_mutate_the_input():
    triad = build_chord(root_pc=0, quality="major", octave=4)
    original = list(triad)
    apply_inversion(triad, 1)
    assert triad == original
