from __future__ import annotations

import random
from collections import Counter

from pytest import mark

from negmas import BinaryComparatorNegotiator, MappingUtilityFunction, make_issue
from negmas.st import HillClimbingSTMechanism, VetoSTMechanism


@mark.parametrize(
    "n_negotiators,n_outcomes,n_steps",
    [(2, 10000, 300), (3, 50, 3), (2, 50, 3), (3, 5, 3)],
)
def test_can_work(n_negotiators, n_outcomes, n_steps):
    mechanism = VetoSTMechanism(outcomes=n_outcomes, n_steps=n_steps)
    ufuns = MappingUtilityFunction.generate_random(n_negotiators, outcomes=n_outcomes)
    for i in range(n_negotiators):
        mechanism.add(
            BinaryComparatorNegotiator(name=f"agent{i}"), preferences=ufuns[i]
        )
    assert mechanism.state.step == 0
    mechanism.step()
    assert mechanism.state.step == 1
    assert mechanism.state.current_offer is not None
    mechanism.run()
    assert mechanism.agreement is not None


@mark.parametrize("n_negotiators,n_outcomes", [(2, 10), (3, 50), (2, 50), (3, 5)])
def test_hill_climbing_mechanism(n_negotiators, n_outcomes):
    mechanism = HillClimbingSTMechanism(outcomes=n_outcomes, n_steps=3)
    ufuns = MappingUtilityFunction.generate_random(n_negotiators, outcomes=n_outcomes)
    for i in range(n_negotiators):
        mechanism.add(
            BinaryComparatorNegotiator(name=f"agent{i}"), preferences=ufuns[i]
        )
    assert mechanism.state.step == 0
    mechanism.step()
    assert mechanism.state.step == 1
    assert mechanism.state.current_offer is not None
    mechanism.run()
    assert mechanism.agreement is not None


@mark.parametrize(
    "issues,outcome,expected",
    [
        ([make_issue(4), make_issue(4)], (1, 1), {(0, 1), (2, 1), (1, 0), (1, 2)}),
        ([make_issue(4)], (0,), {(1,)}),
        ([make_issue(4)], (3,), {(2,)}),
        ([make_issue((3, 8))], (5,), {(4,), (6,)}),
        ([make_issue((0, 10, 5))], (5,), {(0,), (10,)}),
        ([make_issue(["a", "b", "c"])], ("a",), {("b",), ("c",)}),
        ([make_issue(4, optional=True)], (1,), {(None,), (0,), (2,)}),
        ([make_issue(3, optional=True)], (None,), {(0,), (1,), (2,)}),
    ],
)
def test_hill_climbing_neighbors(issues, outcome, expected):
    neighbors = HillClimbingSTMechanism(issues=issues, n_steps=5).neighbors(outcome)
    assert len(neighbors) == len(expected)
    assert set(neighbors) == expected


def test_hill_climbing_next_outcome_is_uniform():
    random.seed(0)
    mechanism = HillClimbingSTMechanism(issues=[make_issue(5)], n_steps=5)
    n, counts = 8000, Counter()
    for _ in range(n):
        mechanism.possible_offers = [(0,), (1,), (2,), (3,)]
        counts[mechanism.next_outcome(None)] += 1
        assert len(mechanism.possible_offers) == 3
    assert all(abs(counts[(i,)] / n - 0.25) < 0.03 for i in range(4))


@mark.parametrize("reserved_value,agrees", [(0.0, True), (2.0, False)])
def test_hill_climbing_exhausted_neighbors(reserved_value, agrees):
    issues = [make_issue(list("abcd")), make_issue(list("abcd"))]
    # no n_steps: the mechanism must end by itself when it runs out of neighbors
    mechanism = HillClimbingSTMechanism(issues=issues, initial_outcome=("a", "a"))
    for _ in range(2):
        ufun = MappingUtilityFunction(
            lambda o: 1.0 if o == ("b", "b") else 0.5 if "b" in o else 0.0,
            issues=issues,
            reserved_value=reserved_value,
        )
        mechanism.add(BinaryComparatorNegotiator(), ufun=ufun)
    for _ in range(100):
        state = mechanism.step()
        if state.ended:
            break
    assert state.ended
    assert mechanism.current_offer == ("b", "b")
    assert state.agreement == (("b", "b") if agrees else None)
    assert state.broken is (not agrees)
