"""Module for mapping functionality."""

from __future__ import annotations

import random
from typing import Iterable

import numpy as np

from negmas.helpers.rand import seedable
from negmas.common import Distribution
from negmas.generics import gmap
from negmas.helpers import get_full_type_name
from negmas.helpers.prob import ScipyDistribution
from negmas.outcomes import Issue, Outcome
from negmas.outcomes.protocols import OutcomeSpace
from negmas.serialization import (
    PYTHON_CLASS_IDENTIFIER,
    deserialize,
    items_to_mapping,
    mapping_to_items,
    needs_mapping_items,
    serialize,
)

from ..base import OutcomeUtilityMapping
from ..prob_ufun import ProbUtilityFunction

__all__ = ["ProbMappingUtilityFunction"]


class ProbMappingUtilityFunction(ProbUtilityFunction):
    """
    Outcome mapping utility function.

    This is the simplest possible utility function and it just maps a set of ``Outcome``s to a set of
    ``Value``s. It is only usable with single-issue negotiations. It can be constructed with either a mapping
    (e.g. a dict) or a callable function.

    Args:
            mapping: Either a callable or a mapping from `Outcome` to `Value`.
            default: value returned for outcomes causing exception (e.g. invalid outcomes).
            name: name of the utility function. If None a random name will be generated.
            reserved_value: The reserved value (utility of not getting an agreement = utility(None) )

    Remarks:
        - If the mapping used failed on the outcome (for example because it is not a valid outcome), then the
        ``default`` value given to the constructor (which defaults to None) will be returned.

    """

    def __init__(
        self, mapping: OutcomeUtilityMapping, default=None, *args, **kwargs
    ) -> None:
        """Initialize the instance.

        Args:
            mapping: Either a callable taking outcomes to distributions, or a dict mapping outcomes to distributions.
            default: The distribution returned when evaluation fails or outcome is not in the mapping.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(*args, **kwargs)
        self.mapping = mapping
        self.default = default

    def to_dict(self, python_class_identifier=PYTHON_CLASS_IDENTIFIER):
        """To dict.

        Args:
            python_class_identifier: Python class identifier.
        """
        d = {python_class_identifier: get_full_type_name(type(self))}
        d.update(super().to_dict(python_class_identifier=python_class_identifier))
        if needs_mapping_items(self.mapping):
            # outcomes (tuples) cannot be YAML/JSON keys: store a list of pairs
            return dict(
                **d,
                mapping_items=mapping_to_items(self.mapping, python_class_identifier),
                default=self.default,
            )
        return dict(
            **d,
            mapping=serialize(
                self.mapping, python_class_identifier=python_class_identifier
            ),
            default=self.default,
        )

    @classmethod
    def from_dict(cls, d, python_class_identifier=PYTHON_CLASS_IDENTIFIER):
        """From dict.

        Args:
            d: D.
            python_class_identifier: Python class identifier.
        """
        d.pop(python_class_identifier, None)
        items = d.pop("mapping_items", None)
        if items is not None:
            d["mapping"] = items_to_mapping(items, python_class_identifier)
        else:
            d["mapping"] = deserialize(
                d["mapping"], python_class_identifier=python_class_identifier
            )
        return cls(**d)

    def eval(self, offer: Outcome | None) -> Distribution | float | None:
        # noinspection PyBroadException
        """Eval.

        Args:
            offer: Offer being considered.

        Returns:
            Distribution | float | None: The result.
        """
        if offer is None:
            return self.reserved_value
        try:
            m = gmap(self.mapping, offer)
        except Exception:
            return self.default

        return m

    def xml(self, issues: list[Issue]) -> str:
        """Generate XML representation (not implemented for probabilistic utility functions).

        Args:
            issues: The issues defining the outcome space.

        Raises:
            NotImplementedError: This utility function type cannot be serialized to XML.
        """
        raise NotImplementedError("Cannot save ProbMappingUtilityFunction to xml")

    @classmethod
    @seedable
    def random(
        cls,
        outcome_space: OutcomeSpace,
        reserved_value=(0.0, 1.0),
        normalized=True,
        max_cardinality: int = 10000,
        type: str = "uniform",
        *,
        seed: int | None = None,
    ):
        # todo: corrrect this for continuous outcome-spaces
        """Generate a random probabilistic mapping utility function.

        Args:
            outcome_space: The space of possible outcomes to generate mappings for.
            reserved_value: The utility for no agreement or range (min, max) for random selection.
            normalized: If True, normalize utility distribution parameters to [0, 1] range.
            max_cardinality: Maximum number of outcomes to sample for discrete approximation.
            type: The type of scipy distribution to use (e.g. 'uniform', 'norm').
            seed: Seed for this call's random draws (see `negmas.seeded`): the same
                seed gives the same result. ``None`` (default) draws from the global
                generators.
        """
        if not isinstance(reserved_value, Iterable):
            reserved_value = (reserved_value, reserved_value)
        os = outcome_space.to_largest_discrete(
            levels=10, max_cardinality=max_cardinality
        )
        mn, rng = 0.0, 1.0
        if not normalized:
            mn = 4 * random.random()
            rng = 4 * random.random()
        locs = np.random.rand(os.cardinality) * rng + mn
        scales = np.random.rand(os.cardinality) * rng + mn
        return cls(
            dict(
                zip(
                    os.enumerate(),
                    (
                        ScipyDistribution(type=type, loc=k, scale=s)
                        for k, s in zip(locs, scales)
                    ),
                )
            ),
            reserved_value=reserved_value[0]  # type: ignore
            + random.random() * (reserved_value[1] - reserved_value[0]),  # type: ignore
        )

    def __str__(self) -> str:
        """str  .

        Returns:
            str: The result.
        """
        return f"mapping: {self.mapping}\ndefault: {self.default}"
