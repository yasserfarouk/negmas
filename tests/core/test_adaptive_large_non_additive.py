"""The adaptive inverter never enumerates a large space for a non-additive ufun.

``AdaptiveInverseUtilityFunction`` picked presorting for any non-additive ufun,
whatever the space's size, and presorting enumerates a discrete space whole --
on a 2.56e10-outcome space that is minutes and gigabytes before the first
offer. ``extreme_outcomes`` (which presorting and search both call first) did
the same, since ``enumerate_or_sample`` honours ``max_cardinality`` only for a
continuous space.
"""

from __future__ import annotations

import time

import pytest

from negmas import make_issue
from negmas.outcomes import make_os
from negmas.outcomes import outcome_space as osmod
from negmas.preferences import LinearAdditiveUtilityFunction, UtilityFunction
from negmas.preferences.inv_ufun import (
    AdaptiveInverseUtilityFunction,
    BIDSInverseUtilityFunction,
    PresortingInverseUtilityFunction,
)
from negmas.preferences.inv_ufun.search import (
    SearchInverseUtilityFunction,
    too_large_to_enumerate,
)


class Opaque(UtilityFunction):
    """A non-additive ufun: only callable, no per-issue structure."""

    def eval(self, offer):
        if offer is None:
            return self.reserved_value
        return float(offer[0] * offer[1] - offer[2])


def _huge():
    return make_os([make_issue(20, f"i{k}") for k in range(8)])  # 2.56e10


def _small():
    return make_os([make_issue(10, f"i{k}") for k in range(3)])  # 1,000


@pytest.fixture
def no_huge_enumeration(monkeypatch):
    cls = osmod.EnumerableCartesianOutcomeSpace
    original = cls.enumerate

    def guarded(self):
        if self.cardinality > 1_000_000:
            raise AssertionError(f"a {self.cardinality:,}-outcome space was enumerated")
        return original(self)

    monkeypatch.setattr(cls, "enumerate", guarded)


def test_too_large_to_enumerate_reads_the_cardinality():
    assert too_large_to_enumerate(_huge())
    assert not too_large_to_enumerate(_small())
    assert not too_large_to_enumerate(make_os([make_issue((0.0, 1.0), "x")]))
    assert not too_large_to_enumerate(None)


def test_extremes_of_a_non_additive_ufun_on_a_huge_space(no_huge_enumeration):
    u = Opaque(outcome_space=_huge(), reserved_value=0.0)
    started = time.perf_counter()
    worst, best = u.extreme_outcomes()
    assert time.perf_counter() - started < 30
    assert worst in u.outcome_space and best in u.outcome_space
    assert u(best) > u(worst)


@pytest.mark.parametrize(
    "kwargs", [{}, {"rational_only": True, "eps": -1, "rel_eps": -1}]
)
def test_adaptive_searches_a_huge_space_for_a_non_additive_ufun(
    kwargs, no_huge_enumeration
):
    u = Opaque(outcome_space=_huge(), reserved_value=100.0)
    inv = AdaptiveInverseUtilityFunction(u, **kwargs)
    started = time.perf_counter()
    inv.init()
    assert time.perf_counter() - started < 30
    assert isinstance(inv.delegate, SearchInverseUtilityFunction)
    best = inv.best()
    assert best is not None and u(best) >= 100.0
    mn, mx = inv.minmax()
    assert mn <= mx
    assert inv.worst_in((u(best) - 50, u(best)), normalized=False) is not None


def test_adaptive_keeps_presorting_on_a_small_space():
    for u in (
        Opaque(outcome_space=_small(), reserved_value=0.0),
        LinearAdditiveUtilityFunction.random(_small(), reserved_value=0.0),
    ):
        inv = AdaptiveInverseUtilityFunction(u)
        inv.init()
        assert isinstance(inv.delegate, PresortingInverseUtilityFunction)
        assert not isinstance(inv.delegate, SearchInverseUtilityFunction)


def test_adaptive_keeps_bids_for_a_huge_additive_ufun(no_huge_enumeration):
    u = LinearAdditiveUtilityFunction.random(_huge(), reserved_value=0.0)
    inv = AdaptiveInverseUtilityFunction(u)
    inv.init()
    assert isinstance(inv.delegate, BIDSInverseUtilityFunction)


def test_default_invert_of_a_non_additive_ufun_on_a_huge_space(no_huge_enumeration):
    # What negmas' offering policies call.
    u = Opaque(outcome_space=_huge(), reserved_value=0.0)
    inv = u.invert(rational_only=True, eps=-1, rel_eps=-1)
    assert inv.best() is not None
