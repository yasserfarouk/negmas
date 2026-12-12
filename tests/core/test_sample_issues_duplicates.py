"""Sampling without replacement returns as many outcomes as asked."""

from negmas.outcomes import make_issue
from negmas.outcomes.issue_ops import sample_issues


def test_sampling_without_replacement_keeps_topping_up_after_duplicates():
    # 70 of 100 draws are crowded with duplicates; each one used to be lost
    # (about 50 came back).
    issues = [make_issue((0, 9), "price"), make_issue((0, 9), "quantity")]
    for _ in range(20):
        sample = list(sample_issues(issues, 70, with_replacement=False))
        assert len(sample) == len(set(sample)) == 70


def test_sampling_without_replacement_more_than_exist_returns_all_quickly():
    import time

    issues = [make_issue(10) for _ in range(4)]  # 10_000 outcomes
    for n in (10_000, 20_000):
        start = time.perf_counter()
        sample = list(
            sample_issues(issues, n, with_replacement=False, fail_if_not_enough=False)
        )
        assert time.perf_counter() - start < 0.5
        assert len(sample) == len(set(sample)) == 10_000


def test_sampling_all_outcomes_is_in_random_order():
    issues = [make_issue((0, 9), "price"), make_issue((0, 9), "quantity")]
    orders = {
        tuple(sample_issues(issues, 100, with_replacement=False)) for _ in range(5)
    }
    assert len(orders) > 1
