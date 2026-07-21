from zone_utils import Debouncer, HysteresisQuantizer, ThresholdHysteresis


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


def test_circular_quantizer_holds_across_the_wrap_point():
    # 3 zones over a circular [0, 1) domain (e.g. a normalized angle):
    # zone0=[0,1/3) zone1=[1/3,2/3) zone2=[2/3,1). The 1.0/0.0 wrap point is
    # the boundary between zone2 and zone0 - a value jittering right across
    # that physical point should hold zone2, not jump straight to zone0.
    q = HysteresisQuantizer(num_zones=3, margin=0.03, circular=True)
    assert q.update(0.50) == 1
    assert q.update(0.999) == 2
    assert q.update(0.001) == 2   # tiny move across the wrap - within margin, holds
    assert q.update(0.05) == 0    # clearly past the margin band now - switches


def test_circular_quantizer_wraps_values_outside_zero_one():
    # 1.1 and -0.1 are outside [0, 1) but represent the same points as 0.1
    # and 0.9 once wrapped (e.g. an angle normalized past a full turn).
    q_over = HysteresisQuantizer(num_zones=4, margin=0.0, circular=True)
    assert q_over.update(1.1) == 0   # wraps to 0.1 -> zone 0

    q_under = HysteresisQuantizer(num_zones=4, margin=0.0, circular=True)
    assert q_under.update(-0.1) == 3  # wraps to 0.9 -> zone 3


def test_threshold_hysteresis_basic():
    h = ThresholdHysteresis(threshold=45.0, margin=8.0)
    assert h.update(10.0) is False
    assert h.update(80.0) is True
    assert h.update(50.0) is True   # within margin band above threshold - holds "on"
    assert h.update(30.0) is False  # clearly below threshold - margin -> switches off


def test_threshold_hysteresis_ignores_jitter_at_the_boundary():
    h = ThresholdHysteresis(threshold=45.0, margin=8.0, initial=False)
    assert h.update(46.0) is False  # just past threshold but inside the margin band
    assert h.update(44.0) is False
    assert h.update(60.0) is True   # clears threshold + margin -> switches on
    assert h.update(40.0) is True   # inside the margin band on the way down - holds
