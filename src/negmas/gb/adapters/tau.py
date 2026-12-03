"""Module for tau functionality."""

from __future__ import annotations

from attrs import define, field
from negmas.common import NegotiatorMechanismInterface
from negmas.gb.adapters.base import NegotiatorAdapter
from negmas.gb.adapters.nearest import NearestOutcomeSelector
from negmas.gb.common import GBState, ResponseType, get_offer
from negmas.gb.components.acceptance import AcceptancePolicy, AcceptAnyRational
from negmas.outcomes import ExtendedOutcome, Outcome
from negmas.preferences import BaseUtilityFunction
from negmas.sao.common import SAOState
from negmas.sao.negotiators.base import SAONegotiator

from negmas import SAOResponse

__all__ = ["TAUNegotiatorAdapter"]


@define(frozen=False)
class UtilityAdapter:
    """
    Changes an offer to match TAU's rules: an outcome already offered is replaced by the
    nearest outcome not offered yet.

    Args:
        ufun: The utility function
        nmi: `NegotiatorMechanismInterface` for the negotiation
        extend_negotiation: Whether to repeat the last offer when no more offers are available
        rational: Only offer rational outcomes except if the original offer was already irrational
        udiff_limit: Change the outcome only if it is possible to find an outcome with a utility within this from the input
        try_above: Try outcomes with higher utilities
        try_below: Try outcomes with lower utilities
        utility_weight: Weight of the utility distance when choosing the nearest outcome
        outcome_weight: Weight of the outcome-space distance when choosing the nearest outcome
        dist_power: Power of the outcome-space distance (see `NearestOutcomeSelector`)
        max_cardinality: Largest number of candidates (larger spaces are sampled)

    Remarks:
        - "Nearest" is ``utility_weight * |du| + outcome_weight * d_outcome`` with both
          distances normalized (see `NearestOutcomeSelector`). The default is nearest in
          utility.
        - ``worse_switching_threshold`` is kept for backward compatibility and ignored.
    """

    ufun: BaseUtilityFunction | None = None
    nmi: NegotiatorMechanismInterface | None = None
    worse_switching_threshold = 0.75
    extend_negotiation: bool = True
    rational: bool = True
    udiff_limit: float = float("inf")
    try_above: bool = True
    try_below: bool = True
    utility_weight: float = 1.0
    outcome_weight: float = 0.0
    dist_power: float = 2.0
    max_cardinality: int = 10_000
    offered: set[Outcome] = field(init=False, factory=set)
    udiff: float = field(init=False, default=0.0)
    n_offers: int = field(init=False, default=0)
    last_offer: Outcome | None = field(init=False, default=None)
    selector: NearestOutcomeSelector = field(init=False, default=None)

    def __attrs_post_init__(self):
        self.selector = NearestOutcomeSelector(
            utility_weight=self.utility_weight,
            outcome_weight=self.outcome_weight,
            dist_power=self.dist_power,
            max_cardinality=self.max_cardinality,
            rational_only=self.rational,
        )

    def _use(self, outcome: Outcome) -> Outcome:
        self.offered.add(outcome)
        self.last_offer = outcome
        return outcome

    def __call__(
        self, outcome: Outcome | ExtendedOutcome | None
    ) -> Outcome | ExtendedOutcome | None:
        """Transforms an outcome to match TAU rules by selecting the nearest unproposed outcome."""
        if isinstance(outcome, ExtendedOutcome):
            outcome = (
                outcome.best_for(self.ufun)
                if self.ufun is not None
                else outcome.outcome
            )
        if outcome is None:
            return outcome
        self.n_offers += 1
        if outcome not in self.offered:
            return self._use(outcome)
        if self.ufun is None and not self.outcome_weight:
            raise ValueError(
                "Unknown ufun. Cannot adapt an SAO offering policy to TAU without knowing the utility function."
            )
        outcome_space = (
            self.nmi.outcome_space
            if self.nmi is not None
            else getattr(self.ufun, "outcome_space", None)
        )
        if outcome_space is None:
            return self._use(outcome)
        u = float(self.ufun(outcome)) if self.ufun is not None else 0.0

        def allow(o: Outcome, uo: float) -> bool:
            if self.ufun is None:
                return True
            if uo > u and not self.try_above:
                return False
            if uo < u and not self.try_below:
                return False
            return abs(uo - u) <= self.udiff_limit

        nearest = self.selector.select(
            outcome,
            self.ufun,
            outcome_space,
            is_valid=lambda o: o not in self.offered,
            allow=allow,
        )
        if nearest is None:
            if self.extend_negotiation and self.last_offer is not None:
                return self.last_offer
            return self._use(outcome)
        if self.ufun is not None:
            self.udiff += abs(float(self.ufun(nearest)) - u)
        return self._use(nearest)

    @property
    def average_u_diff(self) -> float:
        """Returns the average utility difference between original and adapted offers."""
        if not self.n_offers:
            return 0.0
        return self.udiff / self.n_offers

    @property
    def total_u_diff(self) -> float:
        """Returns the total accumulated utility difference from offer adaptations."""
        return self.udiff

    def on_preferences_changed(self, ufun: BaseUtilityFunction | None):
        """Resets the adapter state when the utility function changes."""
        self.ufun = ufun
        self.offered = set()
        self.selector.reset()


# @define(frozen=False)
# class TAUOfferingAdapter(OfferingPolicy):
#     base: OfferingPolicy
#     adapter: UtilityAdapter = field(init=False, factory=UtilityAdapter)
#
#     def __call__(self, state: GBState) -> Outcome | None:
#         self.adapter.ufun = self.base.negotiator.ufun
#         self.adapter.nmi = self.base.negotiator.nmi
#         return self.adapter(super().__call__(state))
#
#     def on_preferences_changed(self, changes):
#         self.base.on_preferences_changed(changes)
#         self.adapter.on_preferences_changed(self.base.negotiator.ufun)
#
#     def before_proposing(self, state: GBState):
#         return self.base.before_proposing(state)
#
#     def after_proposing(self, state: GBState, offer: Outcome | None):
#         return self.base.after_proposing(state, offer)
#
#     def before_responding(self, state: GBState, offer: Outcome | None, source: str):
#         return self.base.before_responding(state, offer, source)
#
#     def after_responding(
#         self,
#         state: GBState,
#         offer: Outcome | None,
#         response: ResponseType,
#         source: str,
#     ):
#         return self.base.after_responding(state, offer, response, source,)
#
#     def on_partner_joined(self, partner: str):
#         return self.base.on_partner_joined(partner)
#
#     def on_partner_left(self, partner: str):
#         return self.base.on_partner_left(partner)
#
#     def on_partner_ended(self, partner: str):
#         return self.base.on_partner_ended(partner)
#
#     def on_partner_proposal(
#         self, state: GBState, partner_id: str, offer: Outcome
#     ) -> None:
#         return self.base.on_partner_proposal(state, partner_id, offer)
#
#     def on_partner_refused_to_propose(self, state: GBState, partner_id: str) -> None:
#         return self.base.on_partner_refused_to_propose(state, partner_id )
#
#     def on_partner_response(
#         self,
#         state: GBState,
#         partner_id: str,
#         outcome: Outcome | None,
#         response: ResponseType,
#     ) -> None:
#         return self.base.on_partner_response(state, partner_id, outcome, response)
#


class TAUNegotiatorAdapter(NegotiatorAdapter):
    """Adapts any `SAONegotiator` to act as a TAU negotiator.

    Args:
        base: The wrapped negotiator.
        acceptance_policy: Acceptance policy used when the base negotiator rejects.
        adapt_call: Whether to also adapt the offers returned from ``__call__``.
        utility_weight: Weight of the utility distance when replacing a repeated offer.
        outcome_weight: Weight of the outcome-space distance when replacing it.
    """

    def __init__(
        self,
        *args,
        base: SAONegotiator,
        acceptance_policy: AcceptancePolicy | None = AcceptAnyRational(),
        adapt_call: bool = False,
        utility_weight: float = 1.0,
        outcome_weight: float = 0.0,
        **kwargs,
    ):
        """Initialize the instance."""
        self._adapt_call = adapt_call
        if acceptance_policy is not None:
            acceptance_policy._negotiator = base
        self.acceptance_policy = acceptance_policy
        self.adapter = UtilityAdapter(
            utility_weight=utility_weight, outcome_weight=outcome_weight
        )
        super().__init__(*args, base=base, **kwargs)

    def __call__(self, state: SAOState | GBState, *args, **kwargs) -> SAOResponse:
        """
        Called by the mechanism to counter the offer. It just calls `respond_` and `propose_` as needed.

        Args:
            state: `SAOState` giving current state of the negotiation.
            offer: The offer to be countered. None means no offer and the agent is requested to propose an offer

        Returns:
            Tuple[ResponseType, Outcome]: The response to the given offer with a counter offer if the response is REJECT

        """
        if isinstance(state, GBState):
            state = self._sao_stat_from_gb_state(state, None)
        base_response = self.base.__call__(state, *args, **kwargs)
        if not self._adapt_call:
            return base_response
        received_offer = get_offer(state, None)
        my_response = base_response.response
        if my_response not in (ResponseType.ACCEPT_OFFER, ResponseType.END_NEGOTIATION):
            if self.acceptance_policy is not None:
                my_response = self.acceptance_policy(state, received_offer, None)
        if my_response == ResponseType.ACCEPT_OFFER:
            my_offer = received_offer
        elif my_response == ResponseType.END_NEGOTIATION:
            my_offer = None
        else:
            my_offer = self.adapter(base_response.outcome)
        if isinstance(my_offer, ExtendedOutcome):
            my_offer = (
                my_offer.best_for(self.ufun)
                if self.ufun is not None
                else my_offer.outcome
            )
        return SAOResponse(my_response, my_offer)

    def propose(
        self, state: GBState, dest: str | None = None
    ) -> Outcome | ExtendedOutcome | None:
        """Generates a proposal by delegating to the base negotiator and adapting the result."""
        return self.adapter(
            self.base.propose(self._sao_stat_from_gb_state(state, self.id), dest=dest)
        )

    def respond(self, state: GBState, source: str | None) -> ResponseType:
        """Evaluates a received offer and returns the appropriate response type."""
        offer = get_offer(state, source)
        adapted_state = self._sao_stat_from_gb_state(state, source)
        response = self.base.respond(adapted_state, source)
        if response == ResponseType.ACCEPT_OFFER:
            return response
        if self.acceptance_policy is not None:
            response = self.acceptance_policy(state, offer, source)
        return response

    def _on_base_joined(self) -> None:
        self.adapter.nmi = self.base.nmi
        self.adapter.ufun = self.base.ufun

    def _on_base_preferences_changed(self) -> None:
        self.adapter.on_preferences_changed(self.base.ufun)
