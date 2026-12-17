import numpy as np
import pytest

from eidverify.metrics import (
    StreamingNegatives,
    equal_error_rate,
    false_accept_rate,
    false_reject_rate,
    frr_at_far,
    threshold_at_far,
)


def test_rates_at_threshold():
    pos = [0.9, 0.8, 0.4, 0.2]
    neg = [0.1, 0.3, 0.5, 0.0]
    assert false_reject_rate(pos, 0.5) == 0.5
    assert false_accept_rate(neg, 0.5) == 0.25  # score == threshold is accepted


@pytest.mark.parametrize("target,accepted", [(0.0, 0), (0.1, 1), (0.25, 2), (1.0, 10)])
def test_threshold_at_far_accepts_at_most_target(target, accepted):
    neg = np.arange(10) / 10  # 0.0 .. 0.9
    t = threshold_at_far(neg, target)
    assert false_accept_rate(neg, t) <= target
    assert int(round(false_accept_rate(neg, t) * 10)) == accepted


def test_threshold_at_far_with_ties():
    neg = [0.5, 0.5, 0.5, 0.1]
    t = threshold_at_far(neg, 0.25)  # may accept 1, but the top 3 are tied
    assert false_accept_rate(neg, t) == 0.0


def test_perfect_separation_has_zero_eer():
    eer, _ = equal_error_rate([0.8, 0.9], [0.1, 0.2])
    assert eer == 0.0


def test_frr_at_far():
    rng = np.random.default_rng(0)
    pos, neg = rng.normal(0.6, 0.1, 5000), rng.normal(0.0, 0.1, 50000)
    frr, t = frr_at_far(pos, neg, 1e-3)
    assert false_accept_rate(neg, t) <= 1e-3
    assert 0.0 <= frr < 0.01


def test_streaming_matches_exact():
    rng = np.random.default_rng(1)
    neg = rng.normal(0, 0.1, 200_000)
    s = StreamingNegatives()
    for chunk in np.array_split(neg, 7):
        s.add(chunk)
    assert s.n == neg.size
    t = s.threshold_at_far(1e-3)
    assert false_accept_rate(neg, t) <= 1e-3
    assert abs(t - threshold_at_far(neg, 1e-3)) < 2e-4  # within one bin
    assert abs(s.far(t) - false_accept_rate(neg, t)) < 1e-4
