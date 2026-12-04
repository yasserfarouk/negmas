from __future__ import annotations

import inspect

import pytest
import yaml

from negmas import (
    AspirationNegotiator,
    ResponseType,
    SAOMechanism,
    SAONegotiator,
    make_issue,
)
from negmas import offer_constraints as oc
from negmas.action_constraints import (
    ActionConstraint,
    ActionConstraintViolation,
    AllActionConstraints,
    AnyActionConstraint,
    InverseActionConstraint,
)
from negmas.gb.adapters import (
    ConstrainedNegotiatorAdapter,
    NearestOutcomeSelector,
    TAUNegotiatorAdapter,
)
from negmas.gb.adapters.tau import UtilityAdapter
from negmas.gb.evaluators.tau import TAUEvaluationStrategy
from negmas.gb.mechanisms import GBMechanism
from negmas.gb.mechanisms.tau import TAUMechanism
from negmas.gb.mechanisms.tauserial import SerialTAUMechanism
from negmas.offer_constraints import (
    ALL_OFFER_CONSTRAINT_TYPES,
    NoOfferingJustRejectedOutcome,
    NoRepeatedOldSelfRejectedOffers,
    NoRepeatedOldSelfOffers,
    NoRepeatedSelfRejectedOffers,
    NoRepeatedSelfOffers,
    NoRepeatedAllOffers,
    NoRepeatedAllRejectedOffers,
    NoRepeatedOldAllOffers,
    NoRepeatedOldAllRejectedOffers,
    NoRepeatedOldOtherOffers,
    NoRepeatedOldOtherRejectedOffers,
    NoRepeatedOtherOffers,
    NoRepeatedOtherRejectedOffers,
    OfferConstraint,
    OfferingMechanismMixin,
    RepeatFinalOfferOnly,
    RepeatLastOfferOnly,
)
from negmas.outcomes import make_os
from negmas.preferences import LinearAdditiveUtilityFunction as LUFun
from negmas.preferences import MappingUtilityFunction
from negmas.st import VetoSTMechanism


class Scripted(SAONegotiator):
    """Proposes the given offers in order (repeating the last) and rejects everything."""

    def __init__(self, offers, accept=False, **kwargs):
        super().__init__(**kwargs)
        self.offers = list(offers)
        self.i = 0
        self.accept = accept
        self.refusals = []

    def propose(self, state, dest=None):
        offer = self.offers[min(self.i, len(self.offers) - 1)]
        self.i += 1
        return offer

    def respond(self, state, source=None):
        return ResponseType.ACCEPT_OFFER if self.accept else ResponseType.REJECT_OFFER

    def on_action_refused(self, state, action, violated, will_retry):
        self.refusals.append((action, tuple(violated), will_retry))


def _mechanism(constraints, n_steps=6, **kwargs) -> SAOMechanism:
    return SAOMechanism(
        issues=[make_issue(10)],
        n_steps=n_steps,
        action_constraints=constraints,
        **kwargs,
    )


def _add_pair(m, a_offers, b_offers):
    ufun = LUFun.random(issues=m.outcome_space.issues, reserved_value=0.0)
    a, b = Scripted(a_offers, name="a"), Scripted(b_offers, name="b")
    m.add(a, ufun=ufun)
    m.add(b, ufun=ufun)
    return a, b


def _offers_of(m, negotiator):
    return [o for n, o in m.trace if n == negotiator.id]


# ---------------------------------------------------------------------------
# violation policies
# ---------------------------------------------------------------------------


def test_offer_constraint_raise_propagates_without_ignoring_exceptions():
    m = _mechanism([NoRepeatedSelfOffers()])
    _add_pair(m, [(1,), (1,)], [(5,), (6,)])
    with pytest.raises(ActionConstraintViolation):
        m.run()


def test_offer_constraint_raise_is_a_negotiator_error_when_ignoring_exceptions():
    m = _mechanism([NoRepeatedSelfOffers()], ignore_negotiator_exceptions=True)
    a, _ = _add_pair(m, [(1,), (1,)], [(5,), (6,)])
    state = m.run()
    assert state.has_error and state.broken
    assert state.erred_negotiator == a.id
    assert "ActionConstraintViolation" in state.error_details
    assert a.refusals and a.refusals[-1][2] is False


def test_offer_constraint_none_replaces_offer():
    m = _mechanism([NoRepeatedSelfOffers()], on_action_constraint_violation="none")
    a, _ = _add_pair(m, [(1,), (1,)], [(5,), (6,)])
    state = m.run()
    # a None offer ends SAO negotiations by default (end_on_no_response)
    assert state.broken and not state.has_error
    assert _offers_of(m, a) == [(1,)]


def test_offer_constraint_retries_then_succeeds():
    m = _mechanism([NoRepeatedSelfOffers()], action_constraint_retries=2, n_steps=4)
    a, _ = _add_pair(m, [(1,), (1,), (1,), (2,), (3,), (4,)], [(5,), (6,), (7,), (8,)])
    state = m.run()
    assert not state.has_error
    assert _offers_of(m, a)[:2] == [(1,), (2,)]
    assert [r[2] for r in a.refusals[:2]] == [True, True]


def test_offer_constraint_retries_exhausted_then_policy():
    m = _mechanism(
        [NoRepeatedSelfOffers()],
        action_constraint_retries=2,
        on_action_constraint_violation="none",
    )
    a, _ = _add_pair(m, [(1,)], [(5,), (6,)])
    state = m.run()
    assert state.broken and not state.has_error
    assert [r[2] for r in a.refusals] == [True, True, False]


def test_constraint_on_violation_overrides_mechanism_policy():
    m = _mechanism([NoRepeatedSelfOffers(on_violation="none")])
    _add_pair(m, [(1,), (1,)], [(5,), (6,)])
    state = m.run()  # would raise under the mechanism's "raise" policy
    assert state.broken and not state.has_error


def test_given_actions_are_checked_but_not_retried():
    from negmas import SAOResponse

    m = _mechanism([NoRepeatedSelfOffers()], action_constraint_retries=3)
    a, _ = _add_pair(m, [(1,), (2,)], [(5,), (6,)])
    m.step()
    m.step()
    with pytest.raises(ActionConstraintViolation):
        m.step({a.id: SAOResponse(ResponseType.REJECT_OFFER, (1,))})


# ---------------------------------------------------------------------------
# the constraints
# ---------------------------------------------------------------------------


def test_no_repeated_old_self_offers_allows_holding_position():
    m = _mechanism([NoRepeatedOldSelfOffers()], n_steps=4)
    a, _ = _add_pair(m, [(1,), (1,), (1,), (1,)], [(5,), (6,), (7,), (8,)])
    assert not m.run().has_error
    assert _offers_of(m, a) == [(1,)] * 4


def test_no_repeated_old_self_offers_refuses_going_back():
    m = _mechanism([NoRepeatedOldSelfOffers()])
    _add_pair(m, [(1,), (2,), (1,)], [(5,), (6,), (7,), (8,)])
    with pytest.raises(ActionConstraintViolation):
        m.run()


def test_rejected_offer_constraints_in_sao():
    m = _mechanism([NoRepeatedSelfRejectedOffers()])
    a, b = _add_pair(m, [(1,), (2,), (1,)], [(5,), (6,), (7,)])
    with pytest.raises(ActionConstraintViolation):
        m.run()
    assert (1,) in m.offer_record(a.id).rejected


class _FakeMechanism(OfferingMechanismMixin):
    """Replays offers and rejections into the real incremental index."""

    def __init__(self, offers=(), rejected=(), just_rejected=None, others=()):
        for o in offers:
            self._record_offer("x", o)
        for o in rejected:
            self._record_rejection("x", o, "y")
        for nid, o, was_rejected in others:
            self._record_offer(nid, o)
            if was_rejected:
                self._record_rejection(nid, o, "x")
        self.offer_record("x").just_rejected = just_rejected

    def offer_of(self, action):
        return action

    def action_for_offer(self, offer):
        return offer


def _record(offers, rejected=(), just_rejected=None, others=()) -> _FakeMechanism:
    return _FakeMechanism(offers, rejected, just_rejected, others)


@pytest.mark.parametrize(
    "constraint,record,offer,expected",
    [
        (NoRepeatedSelfOffers(), _record([(1,), (2,)]), (3,), True),
        (NoRepeatedSelfOffers(), _record([(1,), (2,)]), (2,), False),
        (NoRepeatedOldSelfOffers(), _record([(1,), (2,)]), (2,), True),
        (NoRepeatedOldSelfOffers(), _record([(1,), (2,)]), (1,), False),
        # offered but never rejected: allowed
        (NoRepeatedSelfRejectedOffers(), _record([(1,), (2,)], [(2,)]), (1,), True),
        (NoRepeatedSelfRejectedOffers(), _record([(1,), (2,)], [(2,)]), (2,), False),
        (
            NoRepeatedOldSelfRejectedOffers(),
            _record([(1,), (2,)], [(1,), (2,)]),
            (2,),
            True,
        ),
        (
            NoRepeatedOldSelfRejectedOffers(),
            _record([(1,), (2,)], [(1,), (2,)]),
            (1,),
            False,
        ),
        (NoOfferingJustRejectedOutcome(), _record([], just_rejected=(4,)), (4,), False),
        (NoOfferingJustRejectedOutcome(), _record([], just_rejected=(4,)), (3,), True),
        (RepeatLastOfferOnly(), _record([(1,), (2,)]), (2,), False),
        (RepeatLastOfferOnly(n=2), _record([(1,), (2,)]), (2,), True),
        (RepeatLastOfferOnly(n=3), _record([(1,), (2,)]), (2,), False),
        (RepeatFinalOfferOnly(n=0), _record([(1,), (2,), (2,)]), (3,), False),
        (RepeatFinalOfferOnly(n=0), _record([(1,), (2,), (2,)]), (2,), True),
        (RepeatFinalOfferOnly(n=0), _record([(1,), (2,)]), (3,), True),
        # x offered (1,) then (2,) ((1,) rejected); others=[("y", (5,), True), ("y", (6,), True), ("z", (7,), False)]
        (
            NoRepeatedOtherOffers(),
            _record(
                [(1,)],
                others=[("y", (5,), True), ("y", (6,), True), ("z", (7,), False)],
            ),
            (1,),
            True,
        ),
        (
            NoRepeatedOtherOffers(),
            _record(
                [(1,)],
                others=[("y", (5,), True), ("y", (6,), True), ("z", (7,), False)],
            ),
            (5,),
            False,
        ),
        (
            NoRepeatedOtherOffers(),
            _record(
                [(1,)],
                others=[("y", (5,), True), ("y", (6,), True), ("z", (7,), False)],
            ),
            (7,),
            False,
        ),
        (
            NoRepeatedOldOtherOffers(),
            _record(
                [(1,)],
                others=[("y", (5,), True), ("y", (6,), True), ("z", (7,), False)],
            ),
            (5,),
            False,
        ),
        (
            NoRepeatedOldOtherOffers(),
            _record(
                [(1,)],
                others=[("y", (5,), True), ("y", (6,), True), ("z", (7,), False)],
            ),
            (6,),
            True,
        ),
        (
            NoRepeatedOldOtherOffers(),
            _record(
                [(1,)],
                others=[("y", (5,), True), ("y", (6,), True), ("z", (7,), False)],
            ),
            (7,),
            True,
        ),
        (
            NoRepeatedOtherRejectedOffers(),
            _record(
                [(1,)],
                others=[("y", (5,), True), ("y", (6,), True), ("z", (7,), False)],
            ),
            (6,),
            False,
        ),
        (
            NoRepeatedOtherRejectedOffers(),
            _record(
                [(1,)],
                others=[("y", (5,), True), ("y", (6,), True), ("z", (7,), False)],
            ),
            (7,),
            True,
        ),
        (
            NoRepeatedOldOtherRejectedOffers(),
            _record(
                [(1,)],
                others=[("y", (5,), True), ("y", (6,), True), ("z", (7,), False)],
            ),
            (5,),
            False,
        ),
        (
            NoRepeatedOldOtherRejectedOffers(),
            _record(
                [(1,)],
                others=[("y", (5,), True), ("y", (6,), True), ("z", (7,), False)],
            ),
            (6,),
            True,
        ),
        (
            NoRepeatedAllOffers(),
            _record(
                [(1,), (2,)],
                others=[("y", (5,), True), ("y", (6,), True), ("z", (7,), False)],
            ),
            (1,),
            False,
        ),
        (
            NoRepeatedAllOffers(),
            _record(
                [(1,), (2,)],
                others=[("y", (5,), True), ("y", (6,), True), ("z", (7,), False)],
            ),
            (7,),
            False,
        ),
        (
            NoRepeatedAllOffers(),
            _record(
                [(1,), (2,)],
                others=[("y", (5,), True), ("y", (6,), True), ("z", (7,), False)],
            ),
            (3,),
            True,
        ),
        (
            NoRepeatedOldAllOffers(),
            _record(
                [(1,), (2,)],
                others=[("y", (5,), True), ("y", (6,), True), ("z", (7,), False)],
            ),
            (1,),
            False,
        ),
        (
            NoRepeatedOldAllOffers(),
            _record(
                [(1,), (2,)],
                others=[("y", (5,), True), ("y", (6,), True), ("z", (7,), False)],
            ),
            (2,),
            True,
        ),
        (
            NoRepeatedOldAllOffers(),
            _record(
                [(1,), (2,)],
                others=[("y", (5,), True), ("y", (6,), True), ("z", (7,), False)],
            ),
            (5,),
            False,
        ),
        (
            NoRepeatedOldAllOffers(),
            _record(
                [(1,), (2,)],
                others=[("y", (5,), True), ("y", (6,), True), ("z", (7,), False)],
            ),
            (6,),
            True,
        ),
        (
            NoRepeatedAllRejectedOffers(),
            _record([(1,), (2,)], [(1,)], others=[("y", (5,), True)]),
            (1,),
            False,
        ),
        (
            NoRepeatedAllRejectedOffers(),
            _record([(1,), (2,)], [(1,)], others=[("y", (5,), True)]),
            (5,),
            False,
        ),
        (
            NoRepeatedAllRejectedOffers(),
            _record([(1,), (2,)], [(1,)], others=[("y", (5,), True)]),
            (2,),
            True,
        ),
        (
            NoRepeatedOldAllRejectedOffers(),
            _record([(1,), (2,)], [(1,), (2,)], others=[("y", (5,), True)]),
            (2,),
            True,
        ),
        (
            NoRepeatedOldAllRejectedOffers(),
            _record([(1,), (2,)], [(1,), (2,)], others=[("y", (5,), True)]),
            (5,),
            True,
        ),
        (
            NoRepeatedOldAllRejectedOffers(),
            _record(
                [(1,), (2,)],
                [(1,), (2,)],
                others=[("y", (5,), True), ("y", (6,), False)],
            ),
            (5,),
            False,
        ),
        # the "self" constraints ignore other negotiators' offers
        (
            NoRepeatedSelfOffers(),
            _record(
                [(1,)],
                others=[("y", (5,), True), ("y", (6,), True), ("z", (7,), False)],
            ),
            (5,),
            True,
        ),
    ],
)
def test_offer_constraint_semantics(constraint, record, offer, expected):
    assert constraint(offer, "x", record) is expected
    # actions carrying no offer always pass
    assert constraint(None, "x", record) is True


def test_combinators():
    m = _record([(1,), (2,)])
    unique, old = NoRepeatedSelfOffers(), NoRepeatedOldSelfOffers()
    assert isinstance(unique & old, AllActionConstraints)
    assert isinstance(unique | old, AnyActionConstraint)
    assert isinstance(~unique, InverseActionConstraint)
    assert (unique | old)((2,), "x", m) and not (unique & old)((2,), "x", m)
    assert (~unique)((2,), "x", m) and not (~unique)((3,), "x", m)


def test_every_offer_constraint_is_listed():
    """New offer constraints must be added to ALL_OFFER_CONSTRAINT_TYPES (and so are
    covered by the adapter test below)."""
    defined = {
        obj
        for _, obj in inspect.getmembers(oc, inspect.isclass)
        if issubclass(obj, OfferConstraint)
        and not inspect.isabstract(obj)
        and obj.__module__ == oc.__name__
        and obj is not oc.NoRepeatedOffersConstraint
    }
    assert defined == set(ALL_OFFER_CONSTRAINT_TYPES)


# ---------------------------------------------------------------------------
# adding, removing, plumbing
# ---------------------------------------------------------------------------


def test_add_and_remove_constraints_while_running():
    m = _mechanism([], n_steps=6)
    a, _ = _add_pair(m, [(1,), (2,), (1,), (3,)], [(5,), (6,), (7,), (8,)])
    m.step()
    m.step()
    c = NoRepeatedSelfOffers()
    m.add_action_constraint(c)  # the record was kept before the constraint existed
    assert not m.is_valid_offer((1,), a.id)
    assert m.is_valid_offer((9,), a.id)
    with pytest.raises(ActionConstraintViolation):
        m.step()
    assert m.remove_action_constraint(c)
    assert not m.remove_action_constraint(c)
    assert m.is_valid_offer((1,), a.id)


def test_offer_constraints_need_a_mechanism_with_offers():
    m = VetoSTMechanism(issues=[make_issue(5)], n_steps=3)
    with pytest.raises(TypeError):
        m.add_action_constraint(NoRepeatedSelfOffers())


def test_nmi_and_negotiator_see_constraints():
    c = NoRepeatedSelfOffers()
    m = _mechanism([c])
    a, _ = _add_pair(m, [(1,), (2,)], [(5,), (6,)])
    m.step()
    assert a.nmi.action_constraints == (c,)
    assert not a.nmi.is_valid_offer((1,), a.id)
    assert not a.is_valid_offer((1,))
    assert a.is_valid_offer((2,))


def test_constraints_in_params_and_config():
    c = NoRepeatedSelfOffers(on_violation="none")
    m = _mechanism([c], action_constraint_retries=1)
    assert m.params["action_constraints"] == [c]
    assert m.params["action_constraint_retries"] == 1
    config = m.make_config()
    assert config["action_constraint_retries"] == 1
    yaml.safe_dump(config["action_constraints"])


def test_invalid_policy_and_retries_are_rejected():
    with pytest.raises(ValueError):
        _mechanism([], on_action_constraint_violation="ignore")
    with pytest.raises(ValueError):
        _mechanism([], action_constraint_retries=-1)


# ---------------------------------------------------------------------------
# allow_offering_just_rejected_outcome is now a constraint
# ---------------------------------------------------------------------------


def test_allow_offering_just_rejected_outcome_backward_compatible():
    m = _mechanism([], allow_offering_just_rejected_outcome=False)
    assert any(
        isinstance(_, NoOfferingJustRejectedOutcome) for _ in m.action_constraints
    )
    # b counter-offers exactly what a offered: the offer becomes None (old behaviour)
    a, b = _add_pair(m, [(1,), (2,)], [(1,), (6,)])
    state = m.run()
    assert state.broken and not state.has_error
    assert _offers_of(m, b) == []

    m = _mechanism([], allow_offering_just_rejected_outcome=True)
    assert not m.action_constraints
    a, b = _add_pair(m, [(1,), (2,)], [(1,), (6,)])
    assert not m.run().broken
    assert _offers_of(m, b)[0] == (1,)


def test_allow_offering_just_rejected_outcome_not_duplicated():
    m = _mechanism([], allow_offering_just_rejected_outcome=False)
    clone = _mechanism(
        m.params["action_constraints"], allow_offering_just_rejected_outcome=False
    )
    assert len(clone.action_constraints) == 1


# ---------------------------------------------------------------------------
# GB
# ---------------------------------------------------------------------------


class Raising(TAUNegotiatorAdapter):
    def propose(self, state, dest=None):
        raise RuntimeError("boom")


def _tau_with(*negotiators, **kwargs):
    m = TAUMechanism(issues=[make_issue(10)], **kwargs)
    for n in negotiators:
        m.add(n, ufun=LUFun.random(issues=m.outcome_space.issues, reserved_value=0.0))
    return m


def test_gb_init_keeps_ignore_negotiator_exceptions():
    m = GBMechanism(
        issues=[make_issue(10)],
        n_steps=10,
        evaluator_type=TAUEvaluationStrategy,
        ignore_negotiator_exceptions=True,
    )
    assert m.ignore_negotiator_exceptions
    assert TAUMechanism(
        issues=[make_issue(3)], ignore_negotiator_exceptions=True
    ).ignore_negotiator_exceptions
    assert not TAUMechanism(issues=[make_issue(3)]).ignore_negotiator_exceptions


def test_gb_negotiator_exception_ends_negotiation_when_ignored():
    bad = Raising(base=AspirationNegotiator(), name="bad")
    m = _tau_with(
        TAUNegotiatorAdapter(base=AspirationNegotiator()),
        bad,
        ignore_negotiator_exceptions=True,
    )
    state = m.run()
    assert state.has_error and state.broken
    assert state.erred_negotiator == bad.id
    assert "boom" in state.error_details


def test_gb_negotiator_exception_propagates_when_not_ignored():
    m = _tau_with(
        TAUNegotiatorAdapter(base=AspirationNegotiator()),
        Raising(base=AspirationNegotiator()),
    )
    with pytest.raises(RuntimeError):
        m.run()


def test_gb_offer_constraint_violation_is_a_negotiator_error():
    class Repeating(TAUNegotiatorAdapter):
        def propose(self, state, dest=None):
            return (3,)

    bad = Repeating(base=AspirationNegotiator())
    m = _tau_with(
        TAUNegotiatorAdapter(base=AspirationNegotiator()),
        bad,
        action_constraints=[NoRepeatedSelfOffers()],
        ignore_negotiator_exceptions=True,
    )
    state = m.run()
    assert state.has_error and state.erred_negotiator == bad.id
    assert "ActionConstraintViolation" in state.error_details


def test_tau_runs_with_offer_constraints():
    m = TAUMechanism(
        issues=[make_issue(10)],
        action_constraints=[NoRepeatedOldSelfOffers()],
        ignore_negotiator_exceptions=True,
    )
    for _ in range(2):
        m.add(
            TAUNegotiatorAdapter(base=AspirationNegotiator()),
            ufun=LUFun.random(issues=m.outcome_space.issues, reserved_value=0.0),
        )
    state = m.run()
    assert not state.has_error


def test_serial_tau_uses_repeat_final_offer_only():
    m = SerialTAUMechanism(issues=[make_issue(10)], min_unique=2)
    (constraint,) = m.action_constraints
    assert isinstance(constraint, RepeatFinalOfferOnly)
    assert constraint.n == 2 and constraint.on_violation == "none"


def test_gb_records_offers_and_rejections():
    a = TAUNegotiatorAdapter(base=AspirationNegotiator(), name="a")
    b = TAUNegotiatorAdapter(base=AspirationNegotiator(), name="b")
    m = _tau_with(a, b)
    m.step()
    first = m.state.threads[a.id].new_offer
    assert m.offer_record(a.id).offers == [first]
    if m.state.threads[a.id].new_responses[b.id] == ResponseType.REJECT_OFFER:
        assert first in m.offer_record(a.id).rejected
        assert m.offer_record(b.id).just_rejected == first


# ---------------------------------------------------------------------------
# adapters
# ---------------------------------------------------------------------------


class Stubborn(SAONegotiator):
    """Always offers its best outcome and never accepts: violates every constraint."""

    def propose(self, state, dest=None):
        return self.ufun.best()

    def respond(self, state, source=None):
        return ResponseType.REJECT_OFFER


@pytest.mark.parametrize("constraint_type", ALL_OFFER_CONSTRAINT_TYPES)
@pytest.mark.parametrize("base_type", [Stubborn, AspirationNegotiator])
def test_constrained_adapter_respects_every_offer_constraint(
    constraint_type, base_type
):
    m = SAOMechanism(
        issues=[make_issue(10), make_issue(["a", "b", "c"])],
        n_steps=20,
        action_constraints=[constraint_type()],
    )
    adapters = []
    for _ in range(2):
        adapter = ConstrainedNegotiatorAdapter(base=base_type())
        adapters.append(adapter)
        m.add(
            adapter,
            ufun=LUFun.random(issues=m.outcome_space.issues, reserved_value=0.0),
        )
    state = m.run()  # any violation would raise ActionConstraintViolation
    assert not state.has_error
    # a stubborn negotiator repeats its offer: these constraints forbid that
    if base_type is Stubborn and constraint_type in (
        NoRepeatedSelfOffers,
        NoRepeatedSelfRejectedOffers,
        RepeatLastOfferOnly,
        RepeatFinalOfferOnly,
    ):
        assert all(_.n_repaired for _ in adapters)


def test_constrained_adapter_offers_none_when_nothing_is_valid():
    m = SAOMechanism(
        issues=[make_issue(2)], n_steps=10, action_constraints=[NoRepeatedSelfOffers()]
    )
    for _ in range(2):
        m.add(
            ConstrainedNegotiatorAdapter(base=Stubborn()),
            ufun=LUFun.random(issues=m.outcome_space.issues, reserved_value=0.0),
        )
    state = m.run()
    assert state.broken and not state.has_error


def test_constrained_adapter_forwards_refusals():
    class Recorder(Stubborn):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.refusals = 0

        def on_action_refused(self, *args, **kwargs):
            self.refusals += 1

    m = SAOMechanism(
        issues=[make_issue(10)],
        n_steps=5,
        action_constraints=[NoRepeatedSelfOffers()],
        action_constraint_retries=1,
        on_action_constraint_violation="none",
    )
    base = Recorder()
    # constraint added later is unknown to the adapter's check only if it is applied
    # to the wrong id: here the adapter is the negotiator the mechanism sees.
    m.add(
        ConstrainedNegotiatorAdapter(base=base),
        ufun=LUFun.random(issues=m.outcome_space.issues, reserved_value=0.0),
    )
    m.add(
        Stubborn(), ufun=LUFun.random(issues=m.outcome_space.issues, reserved_value=0.0)
    )
    m.run()
    assert base.refusals == 0  # the adapter never offers a refused outcome


# ---------------------------------------------------------------------------
# nearest outcome selection
# ---------------------------------------------------------------------------


def _two_issue_case():
    os = make_os([make_issue(10, "x"), make_issue(10, "y")])
    # utility depends only on x + y: (1, 8) is as good as (8, 1)
    ufun = MappingUtilityFunction(
        lambda o: (o[0] + o[1]) / 18.0, outcome_space=os, reserved_value=0.0
    )
    return os, ufun


def test_selector_nearest_in_utility_vs_outcome_space():
    os, ufun = _two_issue_case()
    target = (8, 1)
    banned = {(i, 9 - i) for i in range(10)}  # every outcome as good as the target

    def valid(o):
        return o not in banned

    # nearest in outcome space: a neighbour of (8, 1)
    near = NearestOutcomeSelector(utility_weight=0, outcome_weight=1).select(
        target, ufun, os, valid
    )
    assert abs(near[0] - 8) + abs(near[1] - 1) == 1
    # nearest in utility: same utility is gone, so utility differs by one step
    u = NearestOutcomeSelector().select(target, ufun, os, valid)
    assert sum(u) in (8, 10)
    # a mix prefers outcomes that are close in both
    mix = NearestOutcomeSelector(utility_weight=1, outcome_weight=1).select(
        target, ufun, os, valid
    )
    assert sum(mix) in (8, 10) and abs(mix[0] - 8) + abs(mix[1] - 1) == 1


def test_selector_samples_large_spaces():
    os = make_os([make_issue(1000, "x"), make_issue(1000, "y")])
    sel = NearestOutcomeSelector(
        utility_weight=0, outcome_weight=1, max_cardinality=500
    )
    out = sel.select((3, 3), None, os, lambda o: o != (3, 3))
    assert out is not None and len(sel._outcomes) <= 500


def test_tau_utility_adapter_supports_outcome_distance():
    os, ufun = _two_issue_case()

    class _NMI:
        outcome_space = os

    adapter = UtilityAdapter(ufun=ufun, nmi=_NMI(), utility_weight=0, outcome_weight=1)
    assert adapter((8, 1)) == (8, 1)
    second = adapter((8, 1))
    assert second != (8, 1) and abs(second[0] - 8) + abs(second[1] - 1) == 1
    adapter = UtilityAdapter(ufun=ufun, nmi=_NMI())
    adapter((8, 1))
    assert sum(adapter((8, 1))) == 9  # same utility, different outcome


def test_action_constraint_is_abstract():
    with pytest.raises(TypeError):
        ActionConstraint()  # type: ignore


# ---------------------------------------------------------------------------
# constraints on other negotiators' offers and on everyone's
# ---------------------------------------------------------------------------


def test_no_repeated_other_offers_in_sao():
    m = _mechanism([NoRepeatedOtherOffers()])
    a, b = _add_pair(m, [(1,), (2,), (5,)], [(5,), (6,), (7,)])
    with pytest.raises(ActionConstraintViolation) as info:
        m.run()
    assert info.value.negotiator_id == a.id  # a offered b's earlier offer (5,)
    assert m.offered_before((5,), a.id, by="others")
    assert not m.offered_before((5,), a.id, by="self")
    assert m.offered_before((5,), a.id, by="all")


def test_no_repeated_all_offers_in_sao():
    m = _mechanism([NoRepeatedAllOffers()])
    a, b = _add_pair(m, [(1,), (2,), (3,)], [(5,), (6,), (2,)])
    with pytest.raises(ActionConstraintViolation) as info:
        m.run()
    assert info.value.negotiator_id == b.id  # (2,) was already offered by a


def test_countering_with_the_offer_being_rejected_counts_as_rejected():
    # b answers a's (1,) by rejecting it and offering (1,) back: under
    # NoRepeatedOtherRejectedOffers that offer is already rejected.
    m = _mechanism([NoRepeatedOtherRejectedOffers()], one_offer_per_step=True)
    a, b = _add_pair(m, [(1,), (2,)], [(1,), (6,)])
    m.step()  # a proposes (1,)
    assert m.offer_being_rejected(b.id) == (a.id, (1,))
    assert not m.is_valid_offer((1,), b.id)  # what the adapter sees
    assert m.is_valid_offer((3,), b.id)
    with pytest.raises(ActionConstraintViolation):
        m.step()


@pytest.mark.parametrize(
    "constraint_type",
    [
        NoRepeatedOtherOffers,
        NoRepeatedOldOtherOffers,
        NoRepeatedOtherRejectedOffers,
        NoRepeatedOldOtherRejectedOffers,
        NoRepeatedAllOffers,
        NoRepeatedOldAllOffers,
        NoRepeatedAllRejectedOffers,
        NoRepeatedOldAllRejectedOffers,
    ],
)
def test_tau_runs_with_other_and_all_constraints(constraint_type):
    m = TAUMechanism(
        issues=[make_issue(10), make_issue(["a", "b", "c"])],
        action_constraints=[constraint_type()],
    )
    adapters = [
        ConstrainedNegotiatorAdapter(base=AspirationNegotiator()) for _ in range(2)
    ]
    for adapter in adapters:
        m.add(
            adapter,
            ufun=LUFun.random(issues=m.outcome_space.issues, reserved_value=0.0),
        )
    state = m.run()  # any violation would raise ActionConstraintViolation
    assert not state.has_error, state.error_details
    offers = [o for _, o in m.trace if o is not None]
    if constraint_type is NoRepeatedAllOffers:
        assert len(offers) == len(set(offers))
        # TAU needs every negotiator to offer the agreement: impossible here
        assert state.agreement is None
