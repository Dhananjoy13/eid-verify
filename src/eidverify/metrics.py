"""Biometric error rates (ISO/IEC 19795-1 and 30107-3 terms).

Convention everywhere: a higher score means "more likely genuine / bona fide",
and a sample is accepted when score >= threshold.

Face match:  positives = genuine pairs, negatives = impostor pairs
             FMR  = share of impostors accepted
             FNMR = share of genuine pairs rejected
PAD / MAD:   positives = bona fide, negatives = attacks (score = P(bona fide))
             APCER = share of attacks accepted          (same maths as FMR)
             BPCER = share of bona fide rejected        (same maths as FNMR)
"""

from __future__ import annotations

import numpy as np


def _as1d(x) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64).ravel()
    if a.size == 0:
        raise ValueError("empty score array")
    return a


def false_accept_rate(negatives, threshold: float) -> float:
    """FMR (or APCER): fraction of negatives with score >= threshold."""
    neg = _as1d(negatives)
    return float(np.count_nonzero(neg >= threshold) / neg.size)


def false_reject_rate(positives, threshold: float) -> float:
    """FNMR (or BPCER): fraction of positives with score < threshold."""
    pos = _as1d(positives)
    return float(np.count_nonzero(pos < threshold) / pos.size)


def threshold_at_far(negatives, target: float) -> float:
    """Lowest threshold whose false accept rate is <= target.

    With n negatives the smallest non-zero rate is 1/n, so a target below ~10/n
    is not measured reliably (only a handful of errors are allowed).
    """
    neg = np.sort(_as1d(negatives))[::-1]
    k = int(np.floor(target * neg.size))  # number of negatives we may accept
    if k >= neg.size:
        return float(-np.inf)
    # Accept only scores strictly above the (k+1)-th highest negative.
    return float(np.nextafter(neg[k], np.inf))


def error_curve(positives, negatives) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Thresholds and the (far, frr) at each, over every distinct score."""
    pos = np.sort(_as1d(positives))
    neg = np.sort(_as1d(negatives))
    thr = np.unique(np.concatenate([pos, neg]))
    frr = np.searchsorted(pos, thr, side="left") / pos.size
    far = 1.0 - np.searchsorted(neg, thr, side="left") / neg.size
    return thr, far, frr


def equal_error_rate(positives, negatives) -> tuple[float, float]:
    """(EER, threshold). Summary only: never use the EER point as an operating point."""
    thr, far, frr = error_curve(positives, negatives)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2), float(thr[i])


def frr_at_far(positives, negatives, target: float) -> tuple[float, float]:
    """(FNMR at FMR<=target, threshold). Same as BPCER@APCER<=target for PAD/MAD."""
    t = threshold_at_far(negatives, target)
    return false_reject_rate(positives, t), t


class StreamingNegatives:
    """Histogram of a very large set of negative scores (e.g. 10^8 impostor pairs).

    Keeps memory flat. Rates are exact up to the bin width (default 1e-4 in cosine).
    """

    def __init__(self, lo: float = -1.0, hi: float = 1.0, bins: int = 20_000):
        self.edges = np.linspace(lo, hi, bins + 1)
        self.counts = np.zeros(bins, dtype=np.int64)

    def add(self, scores) -> None:
        s = np.clip(np.asarray(scores, dtype=np.float64).ravel(), self.edges[0], self.edges[-1])
        self.counts += np.histogram(s, bins=self.edges)[0]

    @property
    def n(self) -> int:
        return int(self.counts.sum())

    def far(self, threshold: float) -> float:
        """Rate of negatives at or above threshold (rounded up to a bin edge)."""
        i = int(np.searchsorted(self.edges, threshold, side="right")) - 1
        i = min(max(i, 0), self.counts.size)
        return float(self.counts[i:].sum() / self.n)

    def threshold_at_far(self, target: float) -> float:
        """Lowest bin edge whose rate is <= target."""
        tail = np.cumsum(self.counts[::-1])[::-1] / self.n  # tail[i] = rate at edges[i]
        ok = np.nonzero(tail <= target)[0]
        return float(self.edges[ok[0]]) if ok.size else float(self.edges[-1])
