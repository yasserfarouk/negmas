"""Outcomes given as lists are turned into tuples (offers are kept in sets)."""

from __future__ import annotations

import pytest

from negmas.gb.common import ResponseType
from negmas.gb.mechanisms.tau import TAUMechanism
from negmas.gb.negotiators.base import GBNegotiator
from negmas.offer_constraints import NoRepeatedSelfOffers
from negmas.sao import SAOMechanism, SAOResponse
from negmas.sao.negotiators.base import SAONegotiator
from negmas.outcomes import make_issue
from negmas.preferences import LinearAdditiveUtilityFunction as LUFun

ISSUES = [make_issue(5, "a"), make_issue(5, "b")]


class ListProposer(SAONegotiator):
    """Proposes lists and counter-offers with an SAOResponse holding a list."""

    def __init__(self, *args, step=0, **kwargs):
        super().__init__(*args, **kwargs)
        self._k = step

    def propose(self, state, dest=None):
        self._k = (self._k + 1) % 5
        return [self._k, self._k]

    def respond(self, state, source=None):
        return ResponseType.REJECT_OFFER


class ListCounter(ListProposer):
    def __call__(self, state, dest=None):
        offer = self.propose(state)
        return SAOResponse(ResponseType.REJECT_OFFER, offer)


@pytest.mark.parametrize("cls", [ListProposer, ListCounter])
def test_list_outcomes_sao(cls):
    m = SAOMechanism(issues=ISSUES, n_steps=8)
    for i in range(2):
        m.add(cls(name=f"n{i}", step=i), ufun=LUFun.random(issues=ISSUES))
    m.run()
    assert all(isinstance(o, tuple) for _, _, o in m.extended_trace)
    assert all(
        isinstance(o, tuple) for r in m._offer_records.values() for o in r.offered
    )


class RepeatingCounter(ListProposer):
    """Repeats one list offer; only a re-ask (propose) gives a fresh list."""

    def __call__(self, state, dest=None):
        return SAOResponse(ResponseType.REJECT_OFFER, [0, 0])


def test_list_outcomes_sao_reasked_under_constraint():
    m = SAOMechanism(
        issues=ISSUES,
        n_steps=4,
        action_constraints=[NoRepeatedSelfOffers()],
        action_constraint_retries=1,
    )
    for i in range(2):
        m.add(RepeatingCounter(name=f"n{i}"), ufun=LUFun.random(issues=ISSUES))
    m.run()
    offers = [o for _, _, o in m.extended_trace]
    assert len(offers) > 2
    assert all(isinstance(o, tuple) for o in offers)


def test_list_outcomes_sao_given_action():
    m = SAOMechanism(issues=ISSUES, n_steps=8)
    for i in range(2):
        m.add(ListProposer(name=f"n{i}", step=i), ufun=LUFun.random(issues=ISSUES))
    m.step()
    proposer = m.state.current_proposer
    other = next(n.id for n in m.negotiators if n.id != proposer)
    m.step({other: SAOResponse(ResponseType.REJECT_OFFER, [2, 3])})
    m.run()
    offers = [(n, o) for _, n, o in m.extended_trace]
    assert (other, (2, 3)) in offers


class GBListProposer(GBNegotiator):
    def __init__(self, *args, step=0, **kwargs):
        super().__init__(*args, **kwargs)
        self._k = step

    def propose(self, state, dest=None):
        self._k = (self._k + 1) % 5
        return [self._k, self._k]

    def respond(self, state, source=None):
        return ResponseType.REJECT_OFFER


def test_list_outcomes_gb():
    m = TAUMechanism(issues=ISSUES, n_steps=20)
    for i in range(2):
        m.add(GBListProposer(name=f"n{i}", step=i), ufun=LUFun.random(issues=ISSUES))
    m.run()
    assert all(
        isinstance(o, tuple) for r in m._offer_records.values() for o in r.offered
    )
