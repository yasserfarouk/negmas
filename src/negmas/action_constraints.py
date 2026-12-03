"""Action constraints: rules every action of a negotiator must satisfy.

This is the protocol-independent layer. A `Mechanism` holds a list of
`ActionConstraint` objects (``action_constraints=`` or
`Mechanism.add_action_constraint`/`Mechanism.remove_action_constraint`, allowed at
any time) and checks the actions its protocol routes through it. When an action
violates a constraint:

1. The negotiator is told through `Negotiator.on_action_refused`.
2. If retries are left (``action_constraint_retries``), the negotiator is asked again.
3. Otherwise ``on_action_constraint_violation`` decides: ``"raise"`` raises
   `ActionConstraintViolation`, which the protocol handles exactly like an
   exception raised by the negotiator, and ``"none"`` replaces the action by the
   protocol's null action (for offers: the ``None`` offer).

A constraint can override step 3 with its own ``on_violation``.

What an "action" is depends on the protocol. Constraints on offers live in
`negmas.offer_constraints` and work with any mechanism that has offers (SAO, GB).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Literal

from attrs import define, field

from negmas.exceptions import NegMASException

if TYPE_CHECKING:
    from negmas.mechanisms import Mechanism

__all__ = [
    "ViolationAction",
    "ActionConstraint",
    "ActionConstraintViolation",
    "AllActionConstraints",
    "AnyActionConstraint",
    "InverseActionConstraint",
]

ViolationAction = Literal["raise", "none"]
"""What to do with an action that violates a constraint once no retries are left."""


class ActionConstraintViolation(NegMASException):
    """Raised when an action violates action constraints and the policy is ``"raise"``.

    Attributes:
        negotiator_id: ID of the negotiator whose action was refused.
        action: The refused action.
        constraints: The constraints it violated.
    """

    def __init__(
        self, negotiator_id: str, action: Any, constraints: list[ActionConstraint]
    ):
        self.negotiator_id = negotiator_id
        self.action = action
        self.constraints = constraints
        super().__init__(
            f"Action {action} by {negotiator_id} violates constraint(s): "
            f"{', '.join(str(_) for _ in constraints)}"
        )


@define
class ActionConstraint(ABC):
    """Base class of all action constraints.

    Args:
        on_violation: Overrides the mechanism's ``on_action_constraint_violation`` for
            this constraint. ``None`` (default) uses the mechanism's setting.
    """

    on_violation: ViolationAction | None = field(default=None, kw_only=True)

    @abstractmethod
    def __call__(self, action: Any, negotiator_id: str, mechanism: Mechanism) -> bool:
        """Returns True if ``action`` by ``negotiator_id`` satisfies the constraint."""
        ...

    def supports(self, mechanism: Mechanism) -> bool:
        """Whether this constraint can be used with ``mechanism``."""
        return True

    def __and__(self, other: ActionConstraint) -> ActionConstraint:
        """Satisfied only when both constraints are satisfied."""
        return AllActionConstraints([self, other])

    def __or__(self, other: ActionConstraint) -> ActionConstraint:
        """Satisfied when either constraint is satisfied."""
        return AnyActionConstraint([self, other])

    def __invert__(self) -> ActionConstraint:
        """Satisfied when this constraint is not."""
        return InverseActionConstraint(self)


@define
class AllActionConstraints(ActionConstraint):
    """Satisfied when all the given constraints are satisfied."""

    constraints: list[ActionConstraint] = field(factory=list)

    def __call__(self, action: Any, negotiator_id: str, mechanism: Mechanism) -> bool:
        """Returns True if every constraint is satisfied."""
        return all(_(action, negotiator_id, mechanism) for _ in self.constraints)

    def supports(self, mechanism: Mechanism) -> bool:
        """Supported if every constraint is supported."""
        return all(_.supports(mechanism) for _ in self.constraints)


@define
class AnyActionConstraint(ActionConstraint):
    """Satisfied when at least one of the given constraints is satisfied."""

    constraints: list[ActionConstraint] = field(factory=list)

    def __call__(self, action: Any, negotiator_id: str, mechanism: Mechanism) -> bool:
        """Returns True if any constraint is satisfied."""
        return any(_(action, negotiator_id, mechanism) for _ in self.constraints)

    def supports(self, mechanism: Mechanism) -> bool:
        """Supported if every constraint is supported."""
        return all(_.supports(mechanism) for _ in self.constraints)


@define
class InverseActionConstraint(ActionConstraint):
    """Satisfied when the given constraint is not."""

    constraint: ActionConstraint

    def __call__(self, action: Any, negotiator_id: str, mechanism: Mechanism) -> bool:
        """Returns True if the wrapped constraint is violated."""
        return not self.constraint(action, negotiator_id, mechanism)

    def supports(self, mechanism: Mechanism) -> bool:
        """Supported if the wrapped constraint is supported."""
        return self.constraint.supports(mechanism)
