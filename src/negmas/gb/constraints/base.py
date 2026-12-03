"""
Base Constraints on offering constraints
"""

from __future__ import annotations


from abc import ABC, abstractmethod

from attrs import define

from negmas.gb.common import GBState, ThreadState
from negmas.offer_constraints import OfferConstraint

__all__ = [
    "OfferingConstraint",
    "LocalOfferingConstraint",
    "AnyOfferingConstraint",
    "AllOfferingConstraints",
]


@define
class OfferingConstraint(ABC):
    @abstractmethod
    def __call__(
        self, state: GBState | ThreadState, history: list[GBState | ThreadState]
    ) -> bool:
        """
        Base class for all offering constraints

        Args:
            offer (Outcome): Outcome to be checked for validity
            history (list[GBState]): History of past states

        Returns:
            bool
        """
        ...

    def __and__(self, other: OfferingConstraint) -> OfferingConstraint:
        """Combine two constraints with logical AND.

        Args:
            other: The constraint to combine with this one.

        Returns:
            A new constraint that is satisfied only when both constraints are satisfied.
        """
        return AllOfferingConstraints([self, other])

    def __or__(self, other: OfferingConstraint) -> OfferingConstraint:
        """Combine two constraints with logical OR.

        Args:
            other: The constraint to combine with this one.

        Returns:
            A new constraint that is satisfied when either constraint is satisfied.
        """
        return AnyOfferingConstraint([self, other])

    def __invert__(self) -> OfferingConstraint:
        """Satisfied when this constraint is not.

        Returns:
            OfferingConstraint: The result.
        """
        return InverseOfferingConstraint(self)


LocalOfferingConstraint = OfferConstraint
"""Per-thread offering constraints are now `negmas.offer_constraints.OfferConstraint`."""


@define
class AnyOfferingConstraint(OfferingConstraint):
    """AnyOfferingConstraint implementation."""

    constraints: list[OfferingConstraint]

    def __call__(self, *args, **kwargs) -> bool:
        """Make instance callable.

        Args:
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            bool: The result.
        """
        return any([_(*args, **kwargs) for _ in self.constraints])


@define
class AllOfferingConstraints(OfferingConstraint):
    """AllOfferingConstraints implementation."""

    constraints: list[OfferingConstraint]

    def __call__(self, *args, **kwargs) -> bool:
        """Make instance callable.

        Args:
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            bool: The result.
        """
        return all([_(*args, **kwargs) for _ in self.constraints])


@define
class InverseOfferingConstraint(OfferingConstraint):
    """InverseOfferingConstraint implementation."""

    constraint: OfferingConstraint

    def __call__(self, *args, **kwargs) -> bool:
        """Make instance callable.

        Args:
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            bool: The result.
        """
        return not self.constraint(*args, **kwargs)
