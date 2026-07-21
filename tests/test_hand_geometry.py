from hand_geometry import classify_finger_shape
from helpers import build_hand, rotate_hand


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
