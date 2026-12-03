from __future__ import annotations

from negmas.outcomes import make_issue, make_os
from negmas.outcomes.outcome_ops import generalized_minkowski_distance


def test_generalized_minkowski_distance_categorical_counts_mismatches():
    os = make_os([make_issue(["a", "b", "c"], "x"), make_issue(10, "y")])
    assert generalized_minkowski_distance(("a", 3), ("a", 3), os) == 0
    assert generalized_minkowski_distance(("a", 3), ("b", 3), os) == 1
    assert generalized_minkowski_distance(("a", 3), ("b", 3), None) == 1
    assert generalized_minkowski_distance(("a", 3), ("a", 3), None) == 0
    assert generalized_minkowski_distance(("a", 3), ("b", 5), os, dist_power=0) == 2
    assert generalized_minkowski_distance(("a", 3), ("a", 3), os, dist_power=0) == 0
