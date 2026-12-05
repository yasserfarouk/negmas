"""Outcomes base classes."""

from __future__ import annotations

import math
import numbers
import random
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Callable, Generator, Iterable

import numpy as np

from negmas import warnings
from negmas.helpers.numeric import sample
from negmas.helpers.strings import unique_name
from negmas.helpers.types import get_full_type_name
from negmas.protocols import HasMinMax
from negmas.serialization import PYTHON_CLASS_IDENTIFIER, deserialize, serialize

if TYPE_CHECKING:
    from .common import Outcome

__all__ = ["make_issue", "Issue", "DiscreteIssue"]

MAX_CHECKS_OF_COMPARABILITY = 10


def make_issue(values, *args, optional: bool = False, step: int = 1, **kwargs):
    """
    A factory for creating issues based on `values` type as well as the base class of all issues

    Args:
            values: Possible values for the issue
            name: Name of the issue. If not given, a random name will be generated
            optional: If given an `OptionalIssue` will be created
            step: The stride between consecutive values of an integer range (defaults to 1).
                  Only supported for integer ranges.

    Remarks:

        - Issues can be initialized by either an iterable of strings, an integer or a tuple of two values with
          the following meanings:

          - ``list of anything`` : This is an issue that can any value within the given set of values
            (strings, ints, floats, etc). Depending on the types in the list, a different issue type will be created:

                - integers -> CardinalIssue
                - a type that supports subtraction -> OrdinalIssue (with defined order and defined difference between values)
                - otherwise -> CategoricalIssue (without defined order or difference between values)

          - ``int`` : This is a ContiguousIssue that takes any value from 0 to the given value -1 (int)
          - Tuple[ ``int`` , ``int`` ] : This is a ContiguousIssue that can take any integer value in the given limits (min, max)
          - Tuple[ ``int`` , ``int``, ``int`` ] : This is a ContiguousIssue interpreted as (min, max, step) taking
            every ``step``-th integer starting at ``min`` and not exceeding ``max``. The third value is only
            interpreted as a step if it is not larger than ``max - min``. For example ``(0, 10, 2)`` is the issue
            that takes the even values between 0 and 10 inclusive. The same can be achieved by passing
            ``values=(0, 10), step=2``.
          - Tuple[ ``float`` , ``float`` ] : This is a ContinuousIssue that can take any real value in the given limits (min, max)
          - Tuple[ ``int`` , ``inf`` ] : This is a CountableInfiniteIssue that can take any integer value in the given limits
          - Tuple[ ``-inf`` , ``int`` ] : This is a CountableInfiniteIssue that can take any integer value in the given limits
          - Tuple[ ``float`` , ``inf`` ] : This is a ContinuousInfiniteIssue that can take any real value in the given limits
          - Tuple[ ``-inf`` , ``float`` ] : This is a ContinuousInfiniteIssue that can take any real value in the given limits
          - ``str`` (the type) : A `StrIssue` (any string; pass ``min_length``/``max_length``)
          - ``Callable`` : The callable should take no parameters and should act as a generator of issue values. This
             type of issue is always assumed to be neither countable nor continuous and are called uncountable. For
             example, you can use this type to make an issue that generates all integers from 0 to infinity. Most operations are not
             supported on this issue type.
        - If a list is given, min, max must be callable on it.

    Examples:

        >>> from negmas.outcomes import make_issue
        >>> list(make_issue((0, 10), name="q").all)
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

        The even values between 0 and 10 (inclusive) can be defined by passing a step:

        >>> list(make_issue((0, 10), step=2, name="q").all)
        [0, 2, 4, 6, 8, 10]
        >>> list(make_issue((0, 10, 2), name="q").all)
        [0, 2, 4, 6, 8, 10]

        The maximum is clamped down to the largest attainable value:

        >>> issue = make_issue((0, 10, 3), name="q")
        >>> list(issue.all), issue.max_value, issue.cardinality
        ([0, 3, 6, 9], 9, 4)
    """
    from negmas.outcomes.callable_issue import CallableIssue
    from negmas.outcomes.cardinal_issue import DiscreteCardinalIssue
    from negmas.outcomes.categorical_issue import CategoricalIssue
    from negmas.outcomes.contiguous_issue import ContiguousIssue
    from negmas.outcomes.continuous_issue import ContinuousIssue
    from negmas.outcomes.infinite import ContinuousInfiniteIssue, CountableInfiniteIssue
    from negmas.outcomes.optional_issue import OptionalIssue
    from negmas.outcomes.ordinal_issue import DiscreteOrdinalIssue

    if optional:
        return OptionalIssue(make_issue(values, *args, step=step, **kwargs))

    def _no_step(what: str):
        """Raises if a non-default step was requested for an unsupported issue type."""
        if step != 1:
            raise ValueError(
                f"A step ({step}) can only be given for integer ranges but {values} defines {what}"
            )

    if values is str:
        from negmas.outcomes.string_issue import StrIssue

        _no_step("a string issue")
        return StrIssue(*args, **kwargs)
    if isinstance(values, numbers.Integral):
        return ContiguousIssue(int(values), *args, step=step, **kwargs)
    if isinstance(values, tuple):
        if len(values) == 3:
            # (min, max, step) is only a valid range spec if the step fits in the range
            if not (
                isinstance(values[0], numbers.Integral)
                and isinstance(values[1], numbers.Integral)
                and isinstance(values[2], numbers.Integral)
            ):
                raise ValueError(
                    f"Passing {values} is illegal. Three-valued ranges (min, max, step) must be all integers"
                )
            if int(values[2]) > int(values[1]) - int(values[0]):
                raise ValueError(
                    f"Passing {values} is illegal. It is read as (min, max, step) but the step "
                    f"({values[2]}) is larger than the range ({values[1] - values[0]})"
                )
            if step != 1:
                raise ValueError(
                    f"Passing {values} is illegal. A step is given both in `values` and as {step=}"
                )
            return ContiguousIssue(values, *args, **kwargs)  # type: ignore (we know that the types are OK here)
        if len(values) != 2:
            raise ValueError(
                f"Passing {values} is illegal. Issues with ranges need 2-values tuples "
                f"(min, max) or 3-values tuples (min, max, step)"
            )
        if isinstance(values[0], numbers.Integral) and isinstance(
            values[1], numbers.Integral
        ):
            return ContiguousIssue(values, *args, step=step, **kwargs)  # type: ignore (we know that the types are OK here)
        _no_step("a non-integer range")
        if (
            isinstance(values[0], numbers.Integral)
            and values[1] == float("inf")
            or isinstance(values[1], numbers.Integral)
            and values[0] == float("-inf")
        ):
            return CountableInfiniteIssue(values, *args, **kwargs)  # type: ignore (we know that the types are OK here)
        if (
            isinstance(values[0], numbers.Real)
            and values[1] == float("inf")
            or isinstance(values[1], numbers.Real)
            and values[0] == float("-inf")
        ):
            return ContinuousInfiniteIssue(values, *args, **kwargs)
        if isinstance(values[0], numbers.Real) and isinstance(values[1], numbers.Real):
            return ContinuousIssue(values, *args, **kwargs)
        raise ValueError(
            f"Passing {values} with mixed types. Both values must be either integers or reals"
        )
    if isinstance(values, Callable):
        _no_step("a callable")
        return CallableIssue(values, *args, **kwargs)  # type: ignore
    _no_step("an explicit list of values")
    if isinstance(values, Iterable) and all(
        isinstance(_, numbers.Integral) for _ in values
    ):
        return DiscreteCardinalIssue(values, *args, **kwargs)
    if isinstance(values, Iterable):
        v = list(values)[:MAX_CHECKS_OF_COMPARABILITY]
        try:
            for a, b in zip(v[1:], v[:-1]):
                _ = a - b
        except Exception:
            return CategoricalIssue(values, *args, **kwargs)
        return DiscreteOrdinalIssue(values, *args, **kwargs)
    return CategoricalIssue(values, *args, **kwargs)


class Issue(HasMinMax, Iterable, ABC):
    """
    Base class of all issues in NegMAS
    """

    def __init__(self, values, name: str | None = None) -> None:
        """Initializes the instance."""
        self.name = name if name else unique_name("issue", add_time=False, sep="")
        self._value_type = object
        self._values = values
        self._n_values = float("inf")
        self.min_value, self.max_value = None, None
        self._money_issue = False
        if name:
            _name = name.lower()
            self._money_issue = "price" in _name or "money" in _name or "cost" in _name

    @property
    def is_money_issue(self):
        return self._money_issue

    def intersect(self, other: "Issue"):
        """Returns an issue which is the intersection of the two issues and otherwise is the same as this one"""
        from negmas.outcomes.contiguous_issue import ContiguousIssue
        from negmas.outcomes.ordinal_issue import DiscreteOrdinalIssue
        from negmas.outcomes.continuous_issue import ContinuousIssue

        if (
            isinstance(self, ContiguousIssue)
            and isinstance(other, ContiguousIssue)
            and (self.step != 1 or other.step != 1)
        ):
            if (
                self.step == other.step
                and (other.min_value - self.min_value) % self.step == 0
            ):
                # aligned grids: the intersection is itself a stepped range
                lo = max(self._values[0], other._values[0])
                hi = min(self._values[1], other._values[1])
                if hi >= lo:
                    return make_issue((lo, hi), name=self.name, step=self.step)
            # incompatible grids: fall back to enumerating the common values
            common = set(other.all)
            vals = [_ for _ in self.all if _ in common]
            if not vals:
                raise ValueError(
                    f"The intersection of {self} and {other} is empty (incompatible steps)"
                )
            return make_issue(vals, name=self.name)
        if (
            isinstance(self, ContiguousIssue) and isinstance(other, ContiguousIssue)
        ) or (isinstance(self, ContinuousIssue) and isinstance(other, ContinuousIssue)):
            lo = max(self.min_value, other.min_value)
            hi = min(self.max_value, other.max_value)
            if not (math.isfinite(lo) and math.isfinite(hi)):
                # keep the issue kind for (half-)unbounded results
                from negmas.outcomes.infinite import IntIssue, RealIssue

                factory = IntIssue if isinstance(self, ContiguousIssue) else RealIssue
                return factory(
                    self.name,
                    min=lo if math.isfinite(lo) else None,
                    max=hi if math.isfinite(hi) else None,
                )
            return make_issue((lo, hi), name=self.name)
        if isinstance(self, DiscreteOrdinalIssue) and isinstance(
            other, (ContiguousIssue, ContinuousIssue)
        ):
            return make_issue(
                [_ for _ in self.all if other.min_value <= _ <= other.max_value],
                name=self.name,
            )
        if isinstance(other, DiscreteOrdinalIssue) and isinstance(
            self, (ContiguousIssue, ContinuousIssue)
        ):
            return make_issue(
                [_ for _ in other.all if self.min_value <= _ <= self.max_value],
                name=other.name,
            )
        return make_issue(
            list(set(_ for _ in self.all).intersection(set(_ for _ in other.all))),
            name=self.name,
        )

    def _carry_extras(self, new: Issue, memodict: dict | None = None) -> Issue:
        """Gives a copy every attribute set on this issue that its constructor did not set.

        Copies are rebuilt through the constructor, which knows only the issue's
        own state; an attribute a caller attached afterwards (a tag, a unit, a
        date base) used to vanish from every copy -- including the deep copies a
        mechanism makes of each utility function's outcome space.

        Args:
            new: The freshly constructed copy.
            memodict: The deepcopy memo for a deep copy; None for a shallow one.

        Returns:
            ``new``, with the extra attributes.
        """
        import copy

        mine, theirs = getattr(self, "__dict__", None), getattr(new, "__dict__", None)
        if not mine or theirs is None:
            return new
        for k, v in mine.items():
            if k in theirs:
                continue
            try:
                setattr(new, k, v if memodict is None else copy.deepcopy(v, memodict))
            except (AttributeError, TypeError):
                pass
        return new

    def __copy__(self):
        """Returns a shallow copy of the issue."""
        return self._carry_extras(make_issue(name=self.name, values=self._values))

    def __deepcopy__(self, memodict={}):
        """Returns a deep copy of the issue."""
        _ = memodict
        return self._carry_extras(
            make_issue(name=self.name, values=self._values), memodict
        )

    @property
    def value_type(self):
        """
        Returns the type of values in this issue
        """
        return self._value_type

    @property
    def values(self):
        """
        Returns the raw values representation of the issue. Only use if you know what you are doing. To get all the values that can be assigned to this issue use `all` or `generate_values`
        """
        return self._values

    def has_limits(self) -> bool:
        """
        Checks whether the minimum and maximum values of the issue are known
        """
        return self.min_value is not None and self.max_value is not None

    def is_numeric(self) -> bool:
        """
        Checks that each value of this issue is a number
        """
        return issubclass(self._value_type, numbers.Number)

    def has_finite_limits(self) -> bool:
        """
        Checks whether the minimum and maximum values of the issue are known and are finite
        """
        return (
            self.has_limits()
            and self.is_numeric()
            and math.isfinite(self.min_value)
            and math.isfinite(self.max_value)
        )

    def is_integer(self) -> bool:
        """
        Checks that each value of this issue is an integer
        """
        return issubclass(self._value_type, numbers.Integral)

    def is_float(self) -> bool:
        """
        Checks that each value of this issue is a real number
        """
        return issubclass(self._value_type, numbers.Real) and not issubclass(
            self._value_type, numbers.Integral
        )

    @abstractmethod
    def is_continuous(self) -> bool:
        """Whether the values form a continuum (unlike `is_float`, about the type)."""
        ...

    def is_discrete(self) -> bool:
        """Whether the values are countable (not a continuum), possibly infinitely many."""
        return not self.is_continuous()

    def is_finite(self) -> bool:
        """Whether the issue has finitely many values."""
        return self.is_discrete()

    def is_enumerable(self) -> bool:
        """Whether all values can be listed (by `all`/`enumerate`), not only sampled."""
        return self.is_finite()

    def is_discrete_valued(self) -> bool:
        """Whether no value is a real number (about the value type)."""
        return not self.is_float()

    @property
    def cardinality(self) -> int | float:
        """The number of possible outcomes for the issue. Returns infinity for continuous and uncountable spaces"""
        return self._n_values

    @abstractmethod
    def rand(self) -> int | float | str:
        """Picks a random valid value."""

    def rand_valid(self):
        """
        Generates a random  valid value for this issue
        """
        return self.rand()

    @classmethod
    def from_dict(cls, d, python_class_identifier=PYTHON_CLASS_IDENTIFIER):
        """
        Constructs an issue from a dict generated using `to_dict()`
        """
        if isinstance(d, cls):
            return d
        d.pop(python_class_identifier, None)
        d["values"] = deserialize(
            d["values"], python_class_identifier=python_class_identifier
        )
        return cls(values=d.get("values", None), name=d.get("name", None))

    def to_dict(self, python_class_identifier=PYTHON_CLASS_IDENTIFIER):
        """
        Converts the issue to a dictionary from which it can be constructed again using `Issue.from_dict()`
        """
        d = {python_class_identifier: get_full_type_name(type(self))}
        return dict(
            **d,
            values=serialize(
                self.values, python_class_identifier=python_class_identifier
            ),
            name=self.name,
            n_values=self._n_values,
        )

    @abstractmethod
    def is_valid(self, v) -> bool:
        """Checks whether the given value is valid for this issue"""
        ...

    def contains(self, issue: Issue) -> bool:
        """
        Checks weather this issue contains the input issue (i.e. every value in the input issue is in this issue)
        """
        if isinstance(issue, DiscreteIssue) and issue.is_enumerable():
            return all(self.is_valid(_) for _ in issue.all)
        return False

    @property
    def type(self) -> str:
        """
        Returns a nice name for the issue type
        """
        return self.__class__.__name__.lower().replace("issue", "")

    @abstractmethod
    def ordered_value_generator(
        self, n: int | float | None = None, grid=True, compact=False, endpoints=True
    ) -> Generator[int, None, None]:
        """
        A generator that generates at most `n` values (in a stable order)


        Args:
            n: The number of samples. If inf or None, all values will be generated but when the issue is infinite, it will just fail
            grid: Sample on a grid (equally distanced as much as possible)
            compact: If True, the samples will be chosen near each other (see endpoints though)
            endpoints: If given, the first and last index are guaranteed to be in the samples

        Remarks:
            - This function returns a generator for the case when the number of values is very large.
            - If the order is not defined for this issue, this generator will still generate values in the same order every time it is called.
            - If you need a list then use something like:

            >>> from negmas.outcomes import make_issue
            >>> list(make_issue(5).value_generator())
            [0, 1, 2, 3, 4]
            >>> list(int(10 * _) for _ in make_issue((0.0, 1.0)).value_generator(11))
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

        """

    @abstractmethod
    def value_generator(
        self, n: int | float | None = None, grid=True, compact=True, endpoints=True
    ) -> Generator[Any, None, None]:
        """
        A generator that generates at most `n` values (in any order)


        Args:
            grid: Sample on a grid (equally distanced as much as possible)
            compact: If True, the samples will be choosen near each other (see endpoints though)
            endpoints: If given, the first and last index are guaranteed to be in the samples

        Remarks:
            - This function returns a generator for the case when the number of values is very large.
            - If you need a list then use something like:

            >>> from negmas.outcomes import make_issue
            >>> list(make_issue(5).value_generator())
            [0, 1, 2, 3, 4]
            >>> list(int(10 * _) for _ in make_issue((0.0, 1.0)).value_generator(11))
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

        """

    def to_discrete(
        self, n: int | float | None = 10, grid=True, compact=True, endpoints=True
    ) -> DiscreteIssue:
        """
        Converts the issue to a discrete issue by samling from it.

        If the issue is already discret it will just return itself. This method cannot be used to reduce the cardinality of a discrete issue.

        Args:
            n (int | float | None): Number of values in the resulting discrete issue. This will be ignored if the issue is already discrete. The only allowed float value is `float("inf")`. If any other float is passed, it will be silently cast to an int
            grid (bool): Sample on a grid
            compact (bool): Sample around the center
            endpoints (bool): Always incllude minimum and maximum  values

        """
        from negmas.outcomes.categorical_issue import CategoricalIssue

        if isinstance(self, DiscreteIssue):
            return self

        return CategoricalIssue(
            list(self.value_generator(n, grid, compact, endpoints)), name=self.name
        )

    @abstractmethod
    def _to_xml_str(self, indx: int) -> str: ...

    @abstractmethod
    def value_at(self, index: int):
        """
        Returns the value at the given index of the issue. The same index  will have the same values always indepdendent of whether the values of the issue have defined ordering.
        """
        ...

    @abstractmethod
    def rand_outcomes(
        self, n: int, with_replacement=False, fail_if_not_enough=False
    ) -> list:
        """
        Picks n random valid value (at most).

        Args:
            n: The number of outcome values to sample
            with_replacement: If true, sampling is done with replacement (i.e.repetition is allowed)
            fail_if_not_enough: If true, raises an exception if it is not possible to sample exactly
                                `n` values. If false, will sample as many values as possible up to `n`
        Returns:
            A list of sampled values
        """

    @abstractmethod
    def rand_invalid(self):
        """Pick a random *invalid* value"""

    @property
    def all(self) -> Generator[Any, None, None]:
        """
        A generator that generates all possible values.
        """
        if self.is_enumerable():
            return self.value_generator()
        raise ValueError(
            f"The issue ({self}) is not enumerable and `all` cannot be called on it"
        )

    def __getitem__(self, indx):
        """Returns the value at the given index."""
        return self.value_at(indx)

    def __iter__(self):
        """Returns an iterator over all issue values in order."""
        return self.ordered_value_generator().__iter__()

    def __contains__(self, item):
        """Checks if a value or issue is contained within this issue."""
        try:
            if isinstance(item, Issue):
                return self.contains(item)
            return self.is_valid(item)
        except Exception as e:
            warnings.warn(
                f"Testing whether {item} is contained  in {self} threw an exception: {e}. continuing as if it is not",
                warnings.NegmasCaughtExceptionWarning,
            )
        return False

    def __len__(self):
        """Returns the cardinality (number of possible values) of the issue."""
        return self.cardinality

    def __eq__(self, other):
        """Checks equality based on values, step and name."""
        return (
            self.values == other.values
            and self.name == other.name
            and getattr(self, "step", 1) == getattr(other, "step", 1)
        )

    def __hash__(self):
        """Returns a hash based on the string representation."""
        return hash(str(self))

    def __repr__(self):
        """Returns a detailed string representation for debugging."""
        return f"{self.__class__.__name__}({self._values}, {self.name})"

    def __str__(self):
        """Returns a human-readable string showing the issue name and values."""
        return f"{self.name}: {self._values}"


class DiscreteIssue(Issue):
    """
    An `Issue` with a discrete set of values.
    """

    @property
    def cardinality(self) -> int:
        """The number of possible outcomes for the issue. Guaranteed to  be fininte"""
        return self._n_values  # type: ignore

    def is_continuous(self) -> bool:
        """Always returns False since discrete issues are not continuous."""
        return False

    @property
    @abstractmethod
    def all(self) -> Generator[Any, None, None]:
        """
        A generator that generates all possible values.

        Remarks:
            - This function returns a generator for the case when the number of values is very large.
            - If you need a list then use something like:

            >>> from negmas.outcomes import make_issue
            >>> list(make_issue(5).all)
            [0, 1, 2, 3, 4]

        """

    def ordered_value_generator(
        self, n: int | float | None = 10, grid=True, compact=True, endpoints=True
    ) -> Generator[Any, None, None]:
        """Generates values in their natural order, cycling if n exceeds cardinality."""
        _ = compact, grid, endpoints
        m = self.cardinality
        n = m if n is None or not math.isfinite(n) else int(n)

        for i in range(n):
            yield self._values[i % m]

    def value_generator(
        self, n: int | float | None = None, grid=True, compact=True, endpoints=True
    ) -> Generator[Any, None, None]:
        """Generates sampled values based on the specified sampling strategy."""
        m = self.cardinality
        n = m if n is None or not math.isfinite(n) else int(n)

        yield from (
            self._values[_]
            for _ in sample(m, n, grid=grid, compact=compact, endpoints=endpoints)
        )

    def value_at(self, index: int):
        """Returns the value at the given index, raising IndexError if out of bounds."""
        if index < 0 or index > self.cardinality - 1:
            raise IndexError(index)
        return self._values[index]

    def rand(self):
        """Picks a random valid value."""
        return random.choice(self._values)  # type: ignore

    def rand_outcomes(  # type: ignore
        self, n: int, with_replacement=False, fail_if_not_enough=False
    ) -> Iterable[Outcome]:
        """Picks a set of random outcomes"""

        if n > len(self._values) and not with_replacement:
            if fail_if_not_enough:
                raise ValueError(
                    f"Cannot sample {n} outcomes out of {self._values} without replacement"
                )
            else:
                return self._values

        return np.random.choice(
            np.asarray(self._values, dtype=self._value_type),
            size=n,
            replace=with_replacement,
        ).tolist()

    def is_valid(self, v):
        """Checks whether the given value is one of the valid issue values."""
        return v in self._values

    def __getitem__(self, indx):
        """Returns the value at the given index."""
        return self.values(indx)
