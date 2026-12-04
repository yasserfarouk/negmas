"""Regression tests for mechanism bugs fixed alongside the offer constraints."""

from __future__ import annotations

import pytest

from negmas import SAOMechanism, make_issue
from negmas.gb import GBMechanism, SerialTAUMechanism, TAUMechanism
from negmas.gb.adapters import TAUNegotiatorAdapter
from negmas.gb.evaluators.gao import GAOEvaluationStrategy
from negmas.gb.negotiators.timebased import AspirationNegotiator as GBAspiration
from negmas.preferences import LinearAdditiveUtilityFunction as U
from negmas.sao import AspirationNegotiator


def _ufun(m, r=0.0):
    return U.random(issues=m.outcome_space.issues, reserved_value=r)


def test_mechanism_repr_does_not_recurse():
    m = SAOMechanism(issues=[make_issue(5)], n_steps=5)
    for _ in range(2):
        m.add(AspirationNegotiator(), ufun=_ufun(m))
    text = repr(m)
    assert text.startswith("SAOMechanism(") and m.negotiators[0].id in text
    assert str(m) == text
    m.run()
    assert "running=False" in repr(m)


@pytest.mark.parametrize("cls", (SAOMechanism, TAUMechanism))
def test_mechanism_can_be_recreated_from_its_params(cls):
    m = cls(issues=[make_issue(5)], n_steps=5, extra_callbacks=True)
    assert "enable_callbacks" not in m.params
    m2 = cls(outcome_space=m.outcome_space, **m.params)
    assert m2.params == m.params
    assert m2._extra_callbacks


def test_serial_tau_runs():
    for _ in range(3):
        m = SerialTAUMechanism(issues=[make_issue(10), make_issue(5)])
        for _ in range(2):
            m.add(TAUNegotiatorAdapter(base=AspirationNegotiator()), ufun=_ufun(m))
        state = m.run()
        assert not state.has_error, state.error_details
        assert state.agreement is not None


def test_gb_aspiration_responds_in_gao():
    m = GBMechanism(
        issues=[make_issue(10)],
        n_steps=50,
        local_evaluator_type=GAOEvaluationStrategy,
        parallel=False,
    )
    for _ in range(2):
        m.add(GBAspiration(), ufun=_ufun(m))
    state = m.run()
    assert not state.has_error, state.error_details


@pytest.mark.parametrize(
    "check_offers,enforce,cast,offer,expected",
    [
        (False, False, False, (100,), (100,)),
        (True, False, False, (100,), None),
        (True, False, False, (3,), (3,)),
        (True, True, False, (3.0,), None),
        (True, True, True, (3.0,), (3,)),
    ],
)
def test_gb_check_offers(check_offers, enforce, cast, offer, expected):
    m = TAUMechanism(
        issues=[make_issue(10)],
        check_offers=check_offers,
        enforce_issue_types=enforce,
        cast_offers=cast,
    )
    assert m._checked_offer(offer) == expected
    checked = m._checked_offer(offer)
    if expected is not None:
        assert type(checked[0]) is type(expected[0])


@pytest.mark.parametrize("cls", (TAUMechanism, SerialTAUMechanism))
def test_gb_one_thread_per_negotiator(cls):
    m = cls(issues=[make_issue(5)])
    for _ in range(3):
        m.add(TAUNegotiatorAdapter(base=AspirationNegotiator()), ufun=_ufun(m))
    assert len(m._threads) == 3
    for t in m._threads:
        ids = [_.id for _ in t.responders]
        assert len(ids) == len(set(ids)) == 2
        assert t.negotiator.id not in ids
