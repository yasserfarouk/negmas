"""Module for component functionality."""

from __future__ import annotations

from typing import TYPE_CHECKING

from attrs import define


def __setattr__(self, name, value):
    """Sets an attribute on the component."""
    pass


def __delattr__(self, name):
    """Deletes an attribute from the component."""
    pass


if TYPE_CHECKING:
    from ...common import (
        MechanismState,
        NegotiatorMechanismInterface,
        PreferencesChange,
    )
    from ...negotiators import Negotiator
    from ...preferences import BaseUtilityFunction, Preferences

__all__ = ["Component"]


@define
class Component:
    """
    A component that can be added to a `ModularNegotiator`
    """

    _negotiator: Negotiator

    @property
    def negotiator(self):
        """Returns the negotiator this component is attached to."""
        return self._negotiator

    def set_negotiator(self, negotiator: Negotiator) -> None:
        """
        Sets the negotiator of which this component is a part.
        """
        self._negotiator = negotiator

    def on_preferences_changed(self, changes: list[PreferencesChange]):
        """
        Called to inform the component that the ufun has changed and the kinds of change that happened.
        """

    def can_join(
        self,
        nmi: NegotiatorMechanismInterface,
        state: MechanismState,
        *,
        preferences: Preferences | None = None,
        ufun: BaseUtilityFunction | None = None,
        role: str = "negotiator",
    ) -> bool:
        """
        A call back called before joining a negotiation to confirm that we can join it.
        """
        return True

    def after_join(self, nmi: NegotiatorMechanismInterface) -> None:
        """
        A call back called after joining a negotiation to confirm wwe joined.
        """

    def on_negotiation_start(self, state: MechanismState) -> None:
        """
        A call back called at each negotiation start
        """

    def on_round_start(self, state: MechanismState) -> None:
        """
        A call back called at each negotiation round start
        """

    def on_round_end(self, state: MechanismState) -> None:
        """
        A call back called at each negotiation round end
        """

    def on_leave(self, state: MechanismState) -> None:
        """
        A call back called after leaving a negotiation.
        """

    def on_negotiation_end(self, state: MechanismState) -> None:
        """
        A call back called at each negotiation end
        """

    def on_action_refused(self, state, action, violated, will_retry) -> None:
        """
        Called when the mechanism refuses an action of the parent negotiator because it
        violates an action constraint (see `Negotiator.on_action_refused`).
        """

    def on_mechanism_error(self, state: MechanismState) -> None:
        """
        A call back called whenever an error happens in the mechanism. The error and its explanation are accessible in
        `state`
        """

    def before_death(self, cntxt: dict) -> bool:
        """
        Called whenever the parent negotiator is about to be killed by its controller.

        Args:
            cntxt: Context information about the death.

        Returns:
            True if the component agrees to the negotiator being killed, False otherwise.
            Note that the controller can still force-kill the negotiator.
        """
        return True

    def cancel(self, reason=None) -> None:
        """
        Called when the mechanism requests the negotiator to cancel its current processing.

        Args:
            reason: Optional reason for the cancellation.

        Remarks:
            - Components can use this to interrupt long-running computations.
            - The default implementation does nothing.
        """
