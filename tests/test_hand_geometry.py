import pytest

from hand_geometry import classify_finger_shape, thumb_splay_angle_deg, wrist_rotation_angle_deg
from helpers import build_hand, rotate_hand, with_thumb


def test_fist_is_all_curled():
    hand = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)
    assert classify_finger_shape(hand) == (0, 0, 0, 0, 0)


def test_open_palm_is_all_extended():
    hand = build_hand(thumb=1, index=1, middle=1, ring=1, pinky=1)
    assert classify_finger_shape(hand) == (1, 1, 1, 1, 1)


def test_index_only():
    hand = build_hand(thumb=0, index=1, middle=0, ring=0, pinky=0)
    assert classify_finger_shape(hand) == (0, 1, 0, 0, 0)


def test_index_and_middle():
    hand = build_hand(thumb=0, index=1, middle=1, ring=0, pinky=0)
    assert classify_finger_shape(hand) == (0, 1, 1, 0, 0)


def test_index_middle_and_ring():
    hand = build_hand(thumb=0, index=1, middle=1, ring=1, pinky=0)
    assert classify_finger_shape(hand) == (0, 1, 1, 1, 0)


def test_thumb_and_pinky_only():
    hand = build_hand(thumb=1, index=0, middle=0, ring=0, pinky=1)
    assert classify_finger_shape(hand) == (1, 0, 0, 0, 1)


def test_all_curled_except_thumb():
    hand = build_hand(thumb=1, index=0, middle=0, ring=0, pinky=0)
    assert classify_finger_shape(hand) == (1, 0, 0, 0, 0)


def test_classification_is_rotation_invariant():
    # A fist and an open hand should classify the same after rotating the
    # whole hand in-plane by various angles, since curl is measured relative
    # to the palm's own axes (vectors from mcp/wrist) rather than absolute
    # screen y - unlike a naive "tip.y < pip.y" check.
    fist = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)
    open_hand = build_hand(thumb=1, index=1, middle=1, ring=1, pinky=1)
    for angle in (30, 90, 180, 260):
        assert classify_finger_shape(rotate_hand(fist, angle)) == (0, 0, 0, 0, 0), angle
        assert classify_finger_shape(rotate_hand(open_hand, angle)) == (1, 1, 1, 1, 1), angle


def test_wrist_rotation_angle_upright_is_minus_90():
    # An upright hand (fingers pointing up the frame) is the natural resting
    # orientation, mapped to "root position" for inversion.
    hand = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)
    assert wrist_rotation_angle_deg(hand) == pytest.approx(-90.0)


@pytest.mark.parametrize("theta", [45, 120, 200])
def test_wrist_rotation_angle_tracks_hand_rotation(theta):
    hand = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)
    rotated = rotate_hand(hand, theta)
    expected = ((-90 + theta + 180) % 360) - 180  # wrapped into (-180, 180]
    assert wrist_rotation_angle_deg(rotated) == pytest.approx(expected, abs=1e-6)


def test_thumb_splay_angle_near_zero_when_pointing_toward_index():
    # Thumb direction parallel to the wrist->index-mcp reference vector.
    hand = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)
    tucked = with_thumb(hand, thumb_mcp=(0.45, 0.75), thumb_tip=(0.37, 0.52))
    assert thumb_splay_angle_deg(tucked) == pytest.approx(0.0, abs=1e-6)


def test_thumb_splay_angle_is_90_when_perpendicular():
    hand = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)
    perpendicular = with_thumb(hand, thumb_mcp=(0.40, 0.70), thumb_tip=(0.63, 0.62))
    assert thumb_splay_angle_deg(perpendicular) == pytest.approx(90.0, abs=1e-6)


def test_thumb_splay_angle_is_180_when_pointing_directly_away():
    hand = build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0)
    away = with_thumb(hand, thumb_mcp=(0.45, 0.75), thumb_tip=(0.53, 0.98))
    assert thumb_splay_angle_deg(away) == pytest.approx(180.0, abs=1e-6)


def test_thumb_splay_angle_is_independent_of_shape_code_thumb_bit():
    # Same splay geometry (tucked toward index), but the shape-code thumb
    # bit differs (extended vs curled per classify_finger_shape) - the
    # splay angle should be identical either way, since it's a separate
    # measurement.
    tucked_kwargs = dict(thumb_mcp=(0.45, 0.75), thumb_tip=(0.37, 0.52))
    extended_shape_hand = with_thumb(
        build_hand(thumb=1, index=0, middle=0, ring=0, pinky=0), **tucked_kwargs)
    curled_shape_hand = with_thumb(
        build_hand(thumb=0, index=0, middle=0, ring=0, pinky=0), **tucked_kwargs)
    assert thumb_splay_angle_deg(extended_shape_hand) == pytest.approx(
        thumb_splay_angle_deg(curled_shape_hand))
