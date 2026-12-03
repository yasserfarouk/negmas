"""Choosing a replacement for an offer that cannot be made.

`NearestOutcomeSelector` finds the allowed outcome nearest to a given one, where
"nearest" is a weighted combination of the distance in utility (under the
negotiator's ufun) and the distance in the outcome space. Both distances are
normalized to [0, 1] so the weights are comparable:

- utility only (default): ``utility_weight=1, outcome_weight=0``
- outcome space only: ``utility_weight=0, outcome_weight=1``
- any mix: e.g. ``utility_weight=0.7, outcome_weight=0.3``

Used by `TAUNegotiatorAdapter` and `ConstrainedNegotiatorAdapter`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

import numpy as np
from attrs import define, field

from negmas.outcomes import CartesianOutcomeSpace

if TYPE_CHECKING:
    from negmas.outcomes import Outcome, OutcomeSpace
    from negmas.preferences import BaseUtilityFunction

__all__ = ["NearestOutcomeSelector"]


@define
class NearestOutcomeSelector:
    """Selects the allowed outcome nearest to a target outcome.

    Args:
        utility_weight: Weight of the (normalized) utility distance.
        outcome_weight: Weight of the (normalized) outcome-space distance.
        dist_power: Power of the outcome-space distance (2: Euclidean, 1: city-block,
            0 or inf: largest issue difference). Numeric issues contribute their
            difference relative to the issue range; other issues contribute 1 when the
            values differ.
        max_cardinality: Largest number of candidate outcomes. Larger outcome spaces
            are sampled, never enumerated.
        rational_only: If the target is rational (utility at least the reserved
            value), only rational outcomes are considered.

    Remarks:
        - Candidates are cached; call `reset` when the ufun or outcome space changes.
    """

    utility_weight: float = 1.0
    outcome_weight: float = 0.0
    dist_power: float = 2.0
    max_cardinality: int = 10_000
    rational_only: bool = True
    _ufun: Any = field(init=False, default=None)
    _os: Any = field(init=False, default=None)
    _outcomes: list = field(init=False, factory=list)
    _utils: Any = field(init=False, default=None)
    _codes: Any = field(init=False, default=None)
    _numeric: Any = field(init=False, default=None)
    _encoders: list = field(init=False, factory=list)

    def reset(self) -> None:
        """Forgets the cached candidates."""
        self._ufun, self._os, self._outcomes = None, None, []
        self._utils = self._codes = self._numeric = None
        self._encoders = []

    def _prepare(
        self, ufun: BaseUtilityFunction | None, outcome_space: OutcomeSpace
    ) -> None:
        if self._os is outcome_space and self._ufun is ufun and self._outcomes:
            return
        self._ufun, self._os = ufun, outcome_space
        if outcome_space.cardinality <= self.max_cardinality:
            outcomes = list(outcome_space.enumerate_or_sample())
        else:
            outcomes = list(
                outcome_space.sample(self.max_cardinality, fail_if_not_enough=False)
            )
        self._outcomes = outcomes
        if ufun is None:
            self._utils = np.zeros(len(outcomes))
        else:
            self._utils = np.asarray([float(ufun(_)) for _ in outcomes], dtype=float)
        self._encoders = self._make_encoders(outcome_space, outcomes)
        self._numeric = np.asarray([numeric for numeric, _ in self._encoders])
        self._codes = np.asarray(
            [self._encode(_) for _ in outcomes], dtype=float
        ).reshape(len(outcomes), len(self._encoders))

    @staticmethod
    def _make_encoders(
        outcome_space: OutcomeSpace, outcomes: list[Outcome]
    ) -> list[tuple[bool, Callable[[Any], float]]]:
        n_issues = len(outcomes[0]) if outcomes else 0
        issues = (
            outcome_space.issues
            if isinstance(outcome_space, CartesianOutcomeSpace)
            else [None] * n_issues
        )
        encoders = []
        for i, issue in enumerate(issues):
            values = [_[i] for _ in outcomes]
            numeric = (
                issue.is_numeric()
                if issue is not None
                else all(isinstance(_, (int, float)) for _ in values)
            )
            if numeric:
                lo = float(issue.min_value) if issue is not None else min(values)
                hi = float(issue.max_value) if issue is not None else max(values)
                scale = (hi - lo) if hi > lo else 1.0
                encoders.append(
                    (True, lambda v, lo=lo, scale=scale: (float(v) - lo) / scale)
                )
                continue
            index: dict[Any, int] = dict()
            encoders.append(
                (False, lambda v, index=index: float(index.setdefault(v, len(index))))
            )
        return encoders

    def _encode(self, outcome: Outcome) -> list[float]:
        return [enc(v) for (_, enc), v in zip(self._encoders, outcome)]

    def _outcome_distances(self, target: Outcome) -> np.ndarray:
        if not self._encoders:
            return np.zeros(len(self._outcomes))
        t = np.asarray(self._encode(target), dtype=float)
        diff = np.abs(self._codes - t)
        diff = np.where(self._numeric, np.minimum(diff, 1.0), (diff > 0).astype(float))
        if self.dist_power <= 0 or self.dist_power == float("inf"):
            return diff.max(axis=1)
        n = diff.shape[1]
        return (np.power(diff, self.dist_power).sum(axis=1) / n) ** (
            1.0 / self.dist_power
        )

    def select(
        self,
        target: Outcome,
        ufun: BaseUtilityFunction | None,
        outcome_space: OutcomeSpace,
        is_valid: Callable[[Outcome], bool],
        allow: Callable[[Outcome, float], bool] | None = None,
    ) -> Outcome | None:
        """The allowed outcome nearest to ``target``.

        Args:
            target: The outcome to replace.
            ufun: The utility function used for the utility distance (and
                rationality). May be None (then only the outcome distance counts).
            outcome_space: The outcome space to search.
            is_valid: Returns True for outcomes that can be used.
            allow: Optional extra filter receiving the outcome and its utility.

        Returns:
            The nearest outcome passing ``is_valid`` (and ``allow``), or None.
        """
        self._prepare(ufun, outcome_space)
        if not self._outcomes:
            return None
        score = np.zeros(len(self._outcomes))
        candidates = np.ones(len(self._outcomes), dtype=bool)
        if ufun is not None:
            u = float(ufun(target))
            if self.utility_weight:
                urange = float(self._utils.max() - self._utils.min())
                score += (
                    self.utility_weight
                    * np.abs(self._utils - u)
                    / (urange if urange > 0 else 1.0)
                )
            r = ufun.reserved_value
            if self.rational_only and r is not None and u >= r:
                candidates &= self._utils >= r
        if self.outcome_weight or ufun is None or not self.utility_weight:
            score += (self.outcome_weight or 1.0) * self._outcome_distances(target)
        for i in np.argsort(np.where(candidates, score, np.inf), kind="stable"):
            if not candidates[i]:
                break
            outcome = self._outcomes[i]
            if allow is not None and not allow(outcome, float(self._utils[i])):
                continue
            if is_valid(outcome):
                return outcome
        return None
