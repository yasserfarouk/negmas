"""Modular negotiator that combines multiple negotiation components."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any, Iterable

from negmas.common import (
    MechanismState,
    NegotiatorMechanismInterface,
    PreferencesChange,
)

from .components.component import Component
from .negotiator import Negotiator

if TYPE_CHECKING:
    from negmas.preferences import BaseUtilityFunction, Preferences

__all__ = ["ModularNegotiator"]


class ModularNegotiator(Negotiator):
    """
    A generic modular negotiator that can combine multiple negotiation `Component` s.


    This class simply holds a list of components and call them on every event.
    """

    def insert_component(
        self,
        component: Component,
        name: str | None = None,
        index: int = -1,
        override: bool = False,
    ) -> None:
        """
        Adds a component at the given index. If a negative number is given, appends at the end
        """
        if (
            component.negotiator is not None
            and id(component.negotiator) != id(self)
            and not override
        ):
            raise ValueError(
                f"Component {component} already has as parent {component.negotiator.id} that is not the same as this negotiator {self.id}. Cannot add it. To override pass `overrride=True`"
            )
        component.set_negotiator(self)
        if index < 0:
            index = len(self._components)
        self._components.insert(index, component)
        if not name:
            name = str(index)
        self.__component_map[name] = len(self._components)

    def __init__(
        self,
        *args,
        components: Iterable[Component],
        component_names: Iterable[str] | None = None,
        **kwargs,
    ):
        """Initialize the instance.

        Args:
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(*args, **kwargs)
        self._components: list[Component] = []
        self.__component_map: dict[str, int] = dict()
        for c, n in zip(
            components, component_names if component_names else itertools.repeat(None)
        ):
            self.insert_component(c, name=n)

    @property
    def components(self) -> tuple[Component, ...]:
        """Components.

        Returns:
            tuple[Component, ...]: The result.
        """
        return tuple(self._components)

    def remove_component_at(self, index: int) -> None:
        """
        Removes the component at the givne index.
        """
        self._components = self._components[:index] + self._components[index + 1 :]

    def remove_component(self, name: str) -> None:
        """
        Removes the component with the given name
        """
        self.remove_component_at(self.__component_map[name])

    def on_preferences_changed(self, changes: list[PreferencesChange]):
        """
        Called to inform the component that the ufun has changed and the kinds of change that happened.
        """
        for c in self._components:
            c.on_preferences_changed(changes)

    def join(
        self,
        nmi: NegotiatorMechanismInterface,
        state: MechanismState,
        *,
        preferences: Preferences | None = None,
        ufun: BaseUtilityFunction | None = None,
        role: str = "negotiator",
    ) -> bool:
        """Join.

        Args:
            nmi: Nmi.
            state: Current state.

        Returns:
            bool: The result.
        """
        if not all(
            _.can_join(nmi, state, preferences=preferences, ufun=ufun, role=role)
            for _ in self._components
        ):
            return False
        joined = super().join(nmi, state, preferences=preferences, ufun=ufun, role=role)
        if not joined:
            return False
        for c in self._components:
            c.after_join(nmi)
        return joined

    def on_negotiation_start(self, state: MechanismState) -> None:
        """
        A call back called at each negotiation start
        """
        for c in self._components:
            c.on_negotiation_start(state)

    def on_round_start(self, state: MechanismState) -> None:
        """
        A call back called at each negotiation round start
        """
        for c in self._components:
            c.on_round_start(state)

    def on_round_end(self, state: MechanismState) -> None:
        """
        A call back called at each negotiation round end
        """
        for c in self._components:
            c.on_round_end(state)

    def on_leave(self, state: MechanismState) -> None:
        """
        A call back called after leaving a negotiation.
        """
        for c in self._components:
            c.on_leave(state)

    def on_negotiation_end(self, state: MechanismState) -> None:
        """
        A call back called at each negotiation end
        """
        for c in self._components:
            c.on_negotiation_end(state)

    def on_action_refused(self, state, action, violated, will_retry) -> None:
        """Called when the mechanism refuses an action (forwarded to components)."""
        for c in self._components:
            c.on_action_refused(state, action, violated, will_retry)

    def on_mechanism_error(self, state: MechanismState) -> None:
        """
        A call back called whenever an error happens in the mechanism. The error and its explanation are accessible in
        `state`
        """
        for c in self._components:
            c.on_mechanism_error(state)

    def before_death(self, cntxt: dict[str, Any]) -> bool:
        """
        Called whenever the parent is about to kill this negotiator.

        Delegates to all components. Returns False if any component returns False,
        but the controller can still force-kill the negotiator.

        Args:
            cntxt: Context information about the death.

        Returns:
            bool: True if all components agree to the death, False otherwise.
        """
        result = super().before_death(cntxt)
        for c in self._components:
            if not c.before_death(cntxt):
                result = False
        return result

    def cancel(self, reason=None) -> None:
        """
        Called by the mechanism to make the negotiator cancel its current processing.

        Delegates to all components so they can interrupt their processing.

        Args:
            reason: Optional reason for the cancellation.
        """
        super().cancel(reason)
        for c in self._components:
            c.cancel(reason)
