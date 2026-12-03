"""Adapting a negotiator to the offer constraints of the mechanism it negotiates in."""

from __future__ import annotations

from negmas.gb.adapters.base import NegotiatorAdapter
from negmas.gb.adapters.nearest import NearestOutcomeSelector
from negmas.gb.common import GBState, ResponseType
from negmas.outcomes import ExtendedOutcome, Outcome
from negmas.outcomes.common import extract_outcome
from negmas.sao.common import SAOResponse, SAOState
from negmas.sao.negotiators.base import SAONegotiator

__all__ = ["ConstrainedNegotiatorAdapter"]


class ConstrainedNegotiatorAdapter(NegotiatorAdapter):
    """Makes any `SAONegotiator` respect the offer constraints of its mechanism.

    Whenever the wrapped negotiator proposes an outcome the mechanism would refuse
    (see `negmas.offer_constraints`), the adapter offers instead the nearest outcome
    the mechanism accepts. If there is none, it repeats its last offer if that is
    still allowed, and otherwise offers nothing (``None``).

    Args:
        base: The wrapped negotiator.
        utility_weight: Weight of the (normalized) utility distance.
        outcome_weight: Weight of the (normalized) outcome-space distance.
        dist_power: Power of the outcome-space distance.
        max_cardinality: Largest number of candidate outcomes (larger outcome spaces
            are sampled).
        rational_only: Replace a rational offer only by a rational one.

    Remarks:
        - Works for every constraint shipped in `negmas.offer_constraints` (and any
          other constraint that only depends on the offer and the mechanism's
          records), as long as a valid outcome exists among the candidates.
        - When adding a constraint to `negmas.offer_constraints`, check that this
          adapter handles it; ``tests/core/test_offer_constraints.py`` runs the adapter
          against every type in ``ALL_OFFER_CONSTRAINT_TYPES``.

    Example:
        >>> from negmas import SAOMechanism, AspirationNegotiator, make_issue
        >>> from negmas.preferences import LinearAdditiveUtilityFunction as U
        >>> from negmas.offer_constraints import NoRepeatedSelfOffers
        >>> m = SAOMechanism(
        ...     issues=[make_issue(20)],
        ...     n_steps=15,
        ...     action_constraints=[NoRepeatedSelfOffers()],
        ... )
        >>> for _ in range(2):
        ...     _ = m.add(
        ...         ConstrainedNegotiatorAdapter(base=AspirationNegotiator()),
        ...         ufun=U.random(issues=m.outcome_space.issues, reserved_value=0.0),
        ...     )
        >>> m.run().has_error
        False
    """

    def __init__(
        self,
        *args,
        base: SAONegotiator,
        utility_weight: float = 1.0,
        outcome_weight: float = 0.0,
        dist_power: float = 2.0,
        max_cardinality: int = 10_000,
        rational_only: bool = True,
        **kwargs,
    ):
        """Initialize the instance."""
        self.selector = NearestOutcomeSelector(
            utility_weight=utility_weight,
            outcome_weight=outcome_weight,
            dist_power=dist_power,
            max_cardinality=max_cardinality,
            rational_only=rational_only,
        )
        self.n_repaired = 0
        super().__init__(*args, base=base, **kwargs)

    def _on_base_preferences_changed(self) -> None:
        self.selector.reset()

    def repair(
        self, offer: Outcome | ExtendedOutcome | None
    ) -> Outcome | ExtendedOutcome | None:
        """Returns ``offer`` if the mechanism allows it, else an allowed replacement."""
        outcome = extract_outcome(offer)
        if outcome is None or self.is_valid_offer(outcome):
            return offer
        self.n_repaired += 1
        nmi = self.nmi
        replacement = (
            self.selector.select(
                outcome, self.ufun, nmi.outcome_space, is_valid=self.is_valid_offer
            )
            if nmi is not None
            else None
        )
        if replacement is not None:
            return replacement
        last = nmi._mechanism.offer_record(self.id).last if nmi is not None else None  # type: ignore
        if last is not None and self.is_valid_offer(last):
            return last
        return None

    def __call__(self, state: SAOState | GBState, *args, **kwargs) -> SAOResponse:
        """Counters the offer as the base negotiator would, with an allowed offer."""
        response = self.base.__call__(
            self._sao_stat_from_gb_state(state), *args, **kwargs
        )
        if response.response != ResponseType.REJECT_OFFER:
            return response
        outcome = self.repair(response.outcome)
        if outcome is response.outcome:
            return response
        return SAOResponse(ResponseType.REJECT_OFFER, extract_outcome(outcome))

    def propose(
        self, state: GBState, dest: str | None = None
    ) -> Outcome | ExtendedOutcome | None:
        """Proposes as the base negotiator would, with an allowed offer."""
        return self.repair(
            self.base.propose(self._sao_stat_from_gb_state(state, self.id), dest=dest)
        )

    def propose_(
        self, state: GBState, *args, **kwargs
    ) -> Outcome | ExtendedOutcome | None:
        """Proposes as the base negotiator would, with an allowed offer."""
        return self.repair(
            self.base.propose_(self._sao_stat_from_gb_state(state), *args, **kwargs)
        )

    def respond(self, state: GBState, source: str | None = None) -> ResponseType:
        """Responds as the base negotiator would."""
        return self.base.respond(self._sao_stat_from_gb_state(state, source), source)
