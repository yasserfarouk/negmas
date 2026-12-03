"""Base for negotiators that wrap another (SAO) negotiator and adapt its behaviour."""

from __future__ import annotations

from typing import Any

from negmas.gb.common import GBState, ResponseType
from negmas.gb.negotiators.base import GBNegotiator
from negmas.outcomes import ExtendedOutcome, Outcome
from negmas.preferences import BaseUtilityFunction, Preferences
from negmas.sao.common import SAOState
from negmas.sao.negotiators.base import SAONegotiator

__all__ = ["NegotiatorAdapter"]


class NegotiatorAdapter(GBNegotiator):
    """Wraps a ``base`` negotiator, forwarding everything to it.

    Subclasses change what the base negotiator does (e.g. its offers). Converts GB
    states to SAO states, so an SAO negotiator can run under GB mechanisms too.

    Args:
        base: The wrapped negotiator.
    """

    def __init__(self, *args, base: SAONegotiator, **kwargs):
        """Initialize the instance."""
        self.base = base
        super().__init__(*args, **kwargs)

    @property
    def nmi(self):
        """The NMI of the wrapped negotiator (the adapter joins through it)."""
        return self.base.nmi

    def _on_base_joined(self) -> None:
        """Called after the base negotiator joined a negotiation."""

    def _on_base_preferences_changed(self) -> None:
        """Called after the base negotiator's preferences changed."""

    def on_action_refused(self, state, action, violated, will_retry) -> None:
        """Forwards a refused action to the base negotiator."""
        return self.base.on_action_refused(
            self._sao_stat_from_gb_state(state), action, violated, will_retry
        )

    @property
    def java_uuid(self):
        """Returns the Java UUID of the underlying base negotiator."""
        return self.base.java_uuid  # type: ignore

    def _sao_stat_from_gb_state(
        self, state: GBState, source: str | None = None
    ) -> SAOState:
        if isinstance(state, SAOState):
            return state

        thread = None
        if state.started and (source is not None or state.last_thread):
            thread = (
                state.threads[state.last_thread]
                if not source
                else state.threads[source]
            )
        if not state.last_thread:
            return SAOState(
                running=state.running,
                waiting=state.waiting,
                started=state.started,
                step=state.step,
                time=state.time,
                relative_time=state.relative_time,
                broken=state.broken,
                timedout=state.timedout,
                agreement=state.agreement,
                results=state.results,
                n_negotiators=state.n_negotiators,
                has_error=state.has_error,
                error_details=state.error_details,
            )
        assert thread is not None
        return SAOState(
            running=state.running,
            waiting=state.waiting,
            started=state.started,
            step=state.step,
            time=state.time,
            relative_time=state.relative_time,
            broken=state.broken,
            timedout=state.timedout,
            agreement=state.agreement,
            results=state.results,
            n_negotiators=state.n_negotiators,
            has_error=state.has_error,
            error_details=state.error_details,
            current_offer=thread.new_offer,
            current_data=thread.new_data,
            current_proposer=state.last_thread,
            current_proposer_agent=None,
            n_acceptances=len(
                [_ for _ in thread.new_responses if _ == ResponseType.ACCEPT_OFFER]
            ),
            new_offers=[(k, _.new_offer) for k, _ in state.threads.items()],
            new_data=[(k, _.new_data) for k, _ in state.threads.items()],
            new_offerer_agents=[None for _ in state.threads.keys()],
            last_negotiator=state.last_thread,
        )

    def on_partner_proposal(self, state: GBState, *args, **kwargs) -> None:
        """Forwards partner proposal notification to the base negotiator."""
        return self.base.on_partner_proposal(
            self._sao_stat_from_gb_state(state), *args, **kwargs
        )

    def on_partner_response(self, state: GBState, *args, **kwargs) -> None:
        """Forwards partner response notification to the base negotiator."""
        return self.base.on_partner_response(
            self._sao_stat_from_gb_state(state), *args, **kwargs
        )

    def on_partner_ended(self, partner: str):
        """Notifies the base negotiator that a partner has left the negotiation."""
        return self.base.on_partner_ended(partner)

    def propose_(
        self, state: GBState, *args, **kwargs
    ) -> Outcome | ExtendedOutcome | None:
        """Internal proposal method delegating to the base negotiator."""
        return self.base.propose_(self._sao_stat_from_gb_state(state), *args, **kwargs)

    def respond_(self, state: GBState, *args, **kwargs) -> ResponseType:
        """Internal response method delegating to the base negotiator."""
        return self.base.respond_(self._sao_stat_from_gb_state(state), *args, **kwargs)

    def on_preferences_changed(self, *args, **kwargs):
        """Propagates preferences changes to the base negotiator."""
        self.base.on_preferences_changed(*args, **kwargs)
        self._on_base_preferences_changed()

    def set_preferences(
        self, value: Preferences | None, force=False, ignore_exceptions: bool = False
    ) -> Preferences | None:
        """Sets preferences on both this adapter and the base negotiator."""
        super().set_preferences(value, force=force)
        r = self.base.set_preferences(value, force)
        self._on_base_preferences_changed()
        return r

    def before_death(self, cntxt: dict[str, Any]) -> bool:
        """Called before the negotiator is destroyed; delegates to base negotiator."""
        return self.base.before_death(cntxt)

    def isin(self, negotiation_id: str | None) -> bool:
        """Checks if the base negotiator is participating in a given negotiation."""
        return self.base.isin(negotiation_id)

    def add_capabilities(self, capabilities: dict) -> None:
        """Adds capabilities to both this adapter and the base negotiator."""
        super().add_capabilities(capabilities)
        self.base.add_capabilities(capabilities)

    def join(
        self, nmi, state: GBState, *, preferences=None, ufun=None, role="negotiator"
    ) -> bool:
        """Joins a negotiation, initializing the base negotiator and adapter."""
        joined = self.base.join(
            nmi=nmi,
            state=self._sao_stat_from_gb_state(state),
            preferences=preferences,
            ufun=ufun,
            role=role,
        )
        self._on_base_joined()
        return joined

    @property
    def parent(self):
        """Returns the parent controller."""
        return self.base.parent

    @property
    def capabilities(self) -> dict[str, Any]:
        """Returns the capabilities dictionary of the underlying base negotiator."""
        return self.base.capabilities

    @property
    def owner(self):
        """Returns the owner agent of the negotiator."""
        return self.base.owner

    @owner.setter
    def owner(self, owner):
        """Sets the owner."""
        self.base.owner = owner

    def is_acceptable_as_agreement(self, outcome: Outcome) -> bool:
        """Checks if the given outcome is acceptable as a final agreement."""
        return self.base.is_acceptable_as_agreement(outcome)

    def remove_capability(self, name: str) -> None:
        """Removes the specified capability from the base negotiator."""
        self.base.remove_capability(name)

    def on_negotiation_start(self, state: GBState) -> None:
        """Notifies the base negotiator that negotiation has started."""
        return self.base.on_negotiation_start(self._sao_stat_from_gb_state(state))

    def on_round_start(self, state: GBState) -> None:
        """Notifies the base negotiator that a new round has started."""
        return self.base.on_round_start(self._sao_stat_from_gb_state(state))

    def on_mechanism_error(self, state: GBState) -> None:
        """Notifies the base negotiator of a mechanism error."""
        return self.base.on_mechanism_error(self._sao_stat_from_gb_state(state))

    def on_round_end(self, state: GBState) -> None:
        """Notifies the base negotiator that a round has ended."""
        return self.base.on_round_end(self._sao_stat_from_gb_state(state))

    def on_leave(self, state: GBState) -> None:
        """Notifies the base negotiator that we are leaving the negotiation."""
        return self.base.on_leave(self._sao_stat_from_gb_state(state))

    def on_negotiation_end(self, state: GBState) -> None:
        """Notifies the base negotiator that negotiation has ended."""
        return self.base.on_negotiation_end(self._sao_stat_from_gb_state(state))

    def on_notification(self, notification, notifier: str):
        """Forwards notification to both this adapter and the base negotiator."""
        super().on_notification(notification, notifier)
        self.base.on_notification(notification, notifier)

    def cancel(self, reason=None) -> None:
        """Cancels the negotiation with an optional reason."""
        return self.base.cancel(reason)

    @property
    def preferences(self):
        """The utility function attached to that object."""
        return self.base.preferences

    @property
    def crisp_ufun(self):
        """Returns the preferences if it is a CrispUtilityFunction else
        None."""
        return self.base.crisp_ufun

    @crisp_ufun.setter
    def crisp_ufun(self, v):
        """Sets the crisp utility function on the base negotiator."""
        self.base.crisp_ufun = v

    @property
    def prob_ufun(self):
        """Returns the preferences if it is a ProbUtilityFunction else None."""
        return self.base.prob_ufun

    @prob_ufun.setter
    def prob_ufun(self, v):
        """Sets the probabilistic utility function on the base negotiator."""
        self.base.prob_ufun = v

    @property
    def ufun(self) -> BaseUtilityFunction | None:
        """Returns the utility function from the base negotiator."""
        return self.base.ufun

    @ufun.setter
    def ufun(self, v: BaseUtilityFunction):
        """Sets the utility function on the base negotiator."""
        self.base.ufun = v

    @property
    def has_preferences(self) -> bool:
        """Does the entity has an associated ufun?"""
        return self.base.has_preferences

    @property
    def has_cardinal_preferences(self) -> bool:
        """Checks whether the negotiator has cardinal (numeric) utility preferences."""
        return self.base.has_cardinal_preferences

    @property
    def reserved_outcome(self) -> Outcome | None:
        """Returns the outcome received if negotiation fails (i.e., the BATNA)."""
        return self.base.reserved_outcome

    @property
    def reserved_value(self) -> float:
        """Returns the utility value of the reserved outcome (minimum acceptable utility)."""
        return self.base.reserved_value
