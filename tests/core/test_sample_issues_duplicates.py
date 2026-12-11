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
