from zone_utils import Debouncer, HysteresisQuantizer


def test_debouncer_holds_until_n_consecutive_frames():
    d = Debouncer(frames=4)
    assert d.update("a") is None
    assert d.update("a") is None
    assert d.update("a") is None
    assert d.update("a") == "a"  # 4th consecutive matching frame -> stabilizes


def test_debouncer_ignores_a_single_jitter_frame():
    d = Debouncer(frames=4, initial="fist")
    d.update("fist")
    d.update("fist")
    d.update("open")  # one jitter frame - resets the run, doesn't change value
    assert d.value == "fist"
    d.update("fist")
    d.update("fist")
    assert d.value == "fist"


def test_debouncer_switches_after_a_stable_run():
    d = Debouncer(frames=3, initial="fist")
    for _ in range(3):
        d.update("open")
    assert d.value == "open"


def test_hysteresis_quantizer_basic_zones_no_margin():
    q = HysteresisQuantizer(num_zones=4, margin=0.0)
    assert q.update(0.10) == 0
    assert q.update(0.30) == 1
    assert q.update(0.60) == 2
    assert q.update(0.95) == 3


def test_hysteresis_quantizer_ignores_small_boundary_crossings():
    q = HysteresisQuantizer(num_zones=4, margin=0.03)  # zone width = 0.25
    assert q.update(0.10) == 0
    # 0.26 crosses the 0.25 boundary but not by more than the 0.03 margin.
    assert q.update(0.26) == 0
    # 0.30 clears the margin band -> zone actually changes.
    assert q.update(0.30) == 1


def test_hysteresis_quantizer_holds_and_then_switches_back_down():
    q = HysteresisQuantizer(num_zones=4, margin=0.03)
    assert q.update(0.05) == 0
    assert q.update(0.30) == 1   # clears boundary + margin -> switches up
    assert q.update(0.24) == 1   # back within the margin band -> holds
    assert q.update(0.20) == 0   # clearly below lower boundary - margin -> switches back


def test_hysteresis_quantizer_clamps_to_valid_range():
    q = HysteresisQuantizer(num_zones=4, margin=0.0)
    assert q.update(-1.0) == 0
    assert q.update(5.0) == 3
