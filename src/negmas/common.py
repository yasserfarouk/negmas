"""
Common data-structures and classes used by all other modules.

This module does not import anything from the library except during type checking
"""

from __future__ import annotations
import copy as _copy
import copyreg as _copyreg
from collections import namedtuple
from enum import Enum, auto, unique
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Iterable,
    Mapping,
    Protocol,
    Union,
    runtime_checkable,
)

from attrs import asdict, define, field
from .outcomes import (
    CartesianOutcomeSpace,
    EnumerableOutcomeSpace,
    Issue,
    Outcome,
    OutcomeSpace,
)

if TYPE_CHECKING:
    from .mechanisms import Mechanism


__all__ = [
    "NegotiatorDescriptor",
    "NegotiatorMechanismInterface",
    "MechanismState",
    "Value",
    "PreferencesChange",
    "PreferencesChangeType",
    "AgentMechanismInterface",
    "TraceElement",
    "DEFAULT_JAVA_PORT",
    "DEFAULT_RESERVED_VALUE_PENALTY",
    "MechanismAction",
]

DEFAULT_JAVA_PORT = 25337
"""Default port to use for connecting to GENIUS"""

DEFAULT_RESERVED_VALUE_PENALTY = 0.0
"""Default penalty applied when correcting non-finite reserved values (None, inf, -inf, NaN).
The corrected value is set to `ufun.min() - DEFAULT_RESERVED_VALUE_PENALTY`."""


@runtime_checkable
class Distribution(Protocol):
    """
    A protocol representing a probability distribution
    """

    def type(self) -> str:
        """Returns the distribution type (e.g. uniform, normal, ...)"""
        ...

    def mean(self) -> float:
        """Finds the mean"""
        ...

    def prob(self, val: float) -> float:
        """Returns the probability for the given value"""
        ...

    def cum_prob(self, mn: float, mx: float) -> float:
        """Returns the probability for the given range"""
        ...

    def sample(self, size: int = 1, *, seed: int | None = None) -> Iterable[float]:
        """Samples `size` elements from the distribution"""
        ...

    @property
    def loc(self) -> float:
        """Returns the location of the distributon (usually mean)"""
        ...

    @property
    def scale(self) -> float:
        """Returns the scale of the distribution (may be std. dev.)"""
        ...

    @property
    def min(self) -> float:
        """Returns the minimum"""
        ...

    @property
    def max(self) -> float:
        """Returns the maximum"""
        ...

    def is_uniform(self) -> bool:
        """Returns true if this is a uniform distribution"""
        ...

    def is_gaussian(self) -> bool:
        """Returns true if this is a gaussian distribution"""
        ...

    def is_crisp(self) -> bool:
        """Returns true if this is a distribution with all probability at one point (delta(v))"""
        ...

    def __call__(self, val: float) -> float:
        """Returns the probability for the given value"""
        ...

    def __add__(self, other) -> Distribution:
        """Returns the distribution for the sum of samples of `self` and `other`"""
        ...

    def __sub__(self, other) -> Distribution:
        """Returns the distribution for the difference between samples of `self` and `other`"""
        ...

    def __mul__(self, weight: float) -> Distribution:
        """Returns the distribution for the multiplicaiton of samples of `self` with `weight`"""
        ...

    def __lt__(self, other) -> bool:
        """Check that a sample from `self` is ALWAYS less than a sample from other `other`"""
        ...

    def __le__(self, other) -> bool:
        """Check that a sample from `self` is ALWAYS less or equal a sample from other `other`"""
        ...

    def __eq__(self, other) -> bool:
        """Checks for equality of the two distributions"""
        ...

    def __ne__(self, other) -> bool:
        """Checks for ineqlaity of the distributions"""
        ...

    def __gt__(self, other) -> bool:
        """Check that a sample from `self` is ALWAYS greater than a sample from other `other`"""
        ...

    def __ge__(self, other) -> bool:
        """Check that a sample from `self` is ALWAYS greater or equal a sample from other `other`"""
        ...

    def __float__(self) -> float:
        """Converts to a float (usually by calling mean())"""
        ...


Value = Union[Distribution, float]
"""
A value in NegMAS can either be crisp ( float ) or probabilistic ( `Distribution` )
"""


@unique
class PreferencesChangeType(Enum):
    """
    The type of change in preferences.

    Remarks:

        - Returned from `changes` property of `Preferences` to help the owner of the preferences in deciding what to do with the change.
        - Received by the `on_preferences_changed` method of `Rational` entities to inform them about a change in preferences.
        - Note that the `Rational` entity needs to call `changes` explicitly and call its own `on_preferences_changed` to handle changes that happen without assignment to `preferences` of the `Rational` entity.
        - If the `preferences` of the `Rational` agent are changed through assignment, its `on_preferences_changed` will be called with the appropriate `PreferencesChange` list.
        - The `Dissociated` type is deprecated and kept only for backward compatibility. It is never sent by the system.
    """

    General = auto()
    Scale = auto()
    Shift = auto()
    ReservedValue = auto()
    ReservedOutcome = auto()
    UncertaintyReduced = auto()
    UncertaintyIncreased = auto()
    OSRestricted = auto()
    OSExpanded = auto()
    StabilityReduced = auto()
    StabilityIncreased = auto()
    StabilityChanged = auto()
    Initialization = auto()
    Dissociated = auto()  # Deprecated: kept for backward compatibility, never sent


@define(frozen=True)
class PreferencesChange:
    """PreferencesChange implementation."""

    type: PreferencesChangeType = PreferencesChangeType.General
    data: Any = None


#: Field value types that ``MechanismState.__deepcopy__`` shares by reference
#: instead of copying (immutable, so sharing is safe). ``tuple`` is handled
#: separately so nested-but-immutable offers are not copied either.
_IMMUTABLE_STATE_FIELD_TYPES = (type(None), bool, int, float, str, bytes)


def _copy_state_field(v, memo):
    """Returns an independent copy of a single state-field value, fast.

    Used by :meth:`MechanismState.__deepcopy__`. Immutable values are shared by
    reference; list/dict/set containers are rebuilt (recursing into their
    elements so nested mutables stay independent); anything else falls back to
    ``copy.deepcopy`` for safety.
    """
    t = type(v)
    if t in _IMMUTABLE_STATE_FIELD_TYPES:
        return v
    if t is tuple:
        # Tuples are immutable but may *contain* mutables (e.g. ``new_data``
        # entries are ``(negotiator_id, data_dict)``). Share by reference only
        # when every element is itself immutable; otherwise rebuild.
        if all(type(x) in _IMMUTABLE_STATE_FIELD_TYPES for x in v):
            return v
        return tuple(_copy_state_field(x, memo) for x in v)
    if t is list:
        return [_copy_state_field(x, memo) for x in v]
    if t is dict:
        return {k: _copy_state_field(x, memo) for k, x in v.items()}
    if t is set:
        return set(v)
    return _copy.deepcopy(v, memo)


def _attrs_closure(fn) -> dict[str, Any] | None:
    """The free variables of a function generated by attrs (None if not one)."""
    code = getattr(fn, "__code__", None)
    cells = getattr(fn, "__closure__", None)
    if code is None or cells is None:
        return None
    try:
        return dict(zip(code.co_freevars, (c.cell_contents for c in cells)))
    except ValueError:  # an empty cell
        return None


def _shallow_copy_plan(cls: type) -> tuple | None:
    """How `_fast_state_copy` may copy instances of ``cls``, or None.

    ``copy.copy`` copies an attrs class with slots through ``__reduce_ex__(4)``:
    ``cls.__new__(cls)``, then attrs' ``__setstate__`` sets every attribute that
    attrs' ``__getstate__`` returned. When ``cls`` still uses exactly those attrs
    methods (and nothing that ``copy.copy`` consults before them), the same copy
    can be made directly from the attribute names attrs uses. Returns the names
    and the methods whose identity must still hold at copy time.
    """
    getstate = getattr(cls, "__getstate__", None)
    setstate = getattr(cls, "__setstate__", None)
    if (
        getattr(getstate, "__name__", "") != "slots_getstate"
        or getattr(setstate, "__name__", "") != "slots_setstate"
        or getattr(getstate, "__module__", "") != "attr._make"
        or getattr(setstate, "__module__", "") != "attr._make"
    ):
        return None
    get_vars, set_vars = _attrs_closure(getstate), _attrs_closure(setstate)
    if not get_vars or not set_vars:
        return None
    names = get_vars.get("state_attr_names")
    if (
        not isinstance(names, tuple)
        or not all(type(_) is str for _ in names)
        or set_vars.get("state_attr_names") is not names
        or set_vars.get("hash_caching_enabled", True)
        # instances must carry nothing but their slots
        or cls.__dictoffset__ != 0
        or getattr(cls, "__getnewargs_ex__", None) is not None
        or getattr(cls, "__getnewargs__", None) is not None
    ):
        return None
    return names, getstate, setstate


#: Per class: the result of `_shallow_copy_plan` (cached; None means use copy.copy).
_SHALLOW_COPY_PLANS: dict[type, tuple | None] = {}


def _fast_state_copy(state):
    """Returns ``copy.copy(state)``, made faster for attrs classes with slots.

    The result is identical to ``copy.copy``'s: a new instance of the same class
    whose attributes refer to the same values. Classes that customise copying in
    any way ``copy.copy`` would honour are copied by ``copy.copy`` itself.
    """
    cls = type(state)
    if not _uses_fast_state_copy(cls):
        return _copy.copy(state)
    new = cls.__new__(cls)
    for name in _SHALLOW_COPY_PLANS[cls][0]:
        _object_setattr(new, name, getattr(state, name))
    return new


def _uses_fast_state_copy(cls: type) -> bool:
    """Whether `_fast_state_copy` copies instances of ``cls`` directly (right now)."""
    try:
        plan = _SHALLOW_COPY_PLANS[cls]
    except KeyError:
        plan = _SHALLOW_COPY_PLANS[cls] = _shallow_copy_plan(cls)
    return not (
        plan is None
        or getattr(cls, "__copy__", None) is not None
        or cls in _copyreg.dispatch_table
        or cls.__reduce_ex__ is not _OBJECT_REDUCE_EX
        or cls.__reduce__ is not _OBJECT_REDUCE
        or getattr(cls, "__getstate__", None) is not plan[1]
        or cls.__setstate__ is not plan[2]
    )


_OBJECT_REDUCE_EX = object.__reduce_ex__
_DEEPCOPY_DISPATCH = getattr(_copy, "_deepcopy_dispatch", {})
_OBJECT_REDUCE = object.__reduce__
_object_setattr = object.__setattr__


#: Exact types that ``attrs.asdict`` returns unchanged.
_PLAIN_SCALAR_TYPES = frozenset((type(None), bool, int, float, str, bytes))
_NOT_PLAIN = object()


def _plain_value(v):
    """What ``attrs.asdict`` (which retains collection types) makes of a field value
    built only from plain scalars, and exact lists, tuples, sets, frozensets and
    dicts (with scalar keys) of them; `_NOT_PLAIN` for any other value."""
    t = type(v)
    if t in _PLAIN_SCALAR_TYPES:
        return v
    if t is list or t is tuple or t is set or t is frozenset:
        items = []
        for x in v:
            if type(x) not in _PLAIN_SCALAR_TYPES:
                x = _plain_value(x)
                if x is _NOT_PLAIN:
                    return _NOT_PLAIN
            items.append(x)
        return t(items)
    if t is dict:
        d = {}
        for k, x in v.items():
            if type(k) not in _PLAIN_SCALAR_TYPES:
                return _NOT_PLAIN
            if type(x) not in _PLAIN_SCALAR_TYPES:
                x = _plain_value(x)
                if x is _NOT_PLAIN:
                    return _NOT_PLAIN
            d[k] = x
        return d
    return _NOT_PLAIN


def _fast_asdict(inst) -> dict[str, Any]:
    """Returns ``attrs.asdict(inst)``, faster when all values are plain data."""
    d = {}
    for a in inst.__attrs_attrs__:
        name = a.name
        v = getattr(inst, name)
        if type(v) not in _PLAIN_SCALAR_TYPES:
            v = _plain_value(v)
            if v is _NOT_PLAIN:
                return asdict(inst)
        d[name] = v
    return d


def _is_plain_data(v) -> bool:
    """True for exact scalars and exact tuples/lists/sets/frozensets/dicts of them
    (recursively, dict keys included): values whose copying runs no user code and
    cannot fail."""
    t = type(v)
    if t in _PLAIN_SCALAR_TYPES:
        return True
    if t is list or t is tuple or t is set or t is frozenset:
        for x in v:
            if type(x) not in _PLAIN_SCALAR_TYPES and not _is_plain_data(x):
                return False
        return True
    if t is dict:
        for k, x in v.items():
            if type(k) not in _PLAIN_SCALAR_TYPES:
                return False
            if type(x) not in _PLAIN_SCALAR_TYPES and not _is_plain_data(x):
                return False
        return True
    return False


def _deepcopy_is_unobservable(state) -> bool:
    """True when ``copy.deepcopy(state)`` has no effect besides returning a copy.

    That is the case when the copy is made by `MechanismState.__deepcopy__` with
    `_fast_state_copy` taking its direct path and every field holds plain data
    (see `_is_plain_data`): no user code runs and nothing can raise. Discarding
    such a copy without making it is then indistinguishable from making it.
    """
    cls = type(state)
    if (
        cls in _DEEPCOPY_DISPATCH
        or getattr(cls, "__deepcopy__", None) is not MechanismState.__deepcopy__
        or not _uses_fast_state_copy(cls)
    ):
        return False
    for name in _SHALLOW_COPY_PLANS[cls][0]:
        v = getattr(state, name)
        if type(v) not in _PLAIN_SCALAR_TYPES and not _is_plain_data(v):
            return False
    return True


@define
class MechanismState:
    """Encapsulates the mechanism state at any point"""

    running: bool = False
    """Whether the negotiation has started and did not yet finish"""
    waiting: bool = False
    """Whether the negotiation is waiting for some negotiator to respond"""
    started: bool = False
    """Whether the negotiation has started"""
    step: int = 0
    """The current round of the negotiation"""
    time: float = 0.0
    """The current real time of the negotiation."""
    relative_time: float = 0.0
    """A number in the period [0, 1] giving the relative time of the negotiation.
    Relative time is calculated as ``max(step/n_steps, time/time_limit)``.
    """
    broken: bool = False
    """True if the negotiation has started and ended with an END_NEGOTIATION"""
    timedout: bool = False
    """True if the negotiation was timedout"""
    ended_without_starting: bool = False
    """True if the mechanism gave up on the negotiation before it ever started and no
    later step can start it (it was left with too few negotiators and cannot accept
    more). Terminal states that the negotiation actually reached are reported by
    `broken`/`timedout`/`agreement` instead, and `started` stays False here."""
    agreement: Outcome | None = None
    """Agreement at the end of the negotiation (it is always None until an agreement is reached)."""
    results: Outcome | OutcomeSpace | tuple[Outcome] | None = None
    """In its simplest form, an agreement is a single outcome (or None for failure).
    Nevertheless, it can be a tuple of outcomes or even a complete outcome space.
    """
    n_negotiators: int = 0
    """Number of agents currently in the negotiation. Notice that this may change
    over time if the mechanism supports dynamic entry"""
    has_error: bool = False
    """Does the mechanism have any errors"""
    error_details: str = ""
    """Details of the error if any"""
    erred_negotiator: str = ""
    """ID of the negotiator that raised the last error"""
    erred_agent: str = ""
    """ID of the agent owning the negotiator that raised the last error"""

    def __hash__(self):
        """Returns a hash based on the state's dict representation."""
        return hash(self.asdict())

    @property
    def ended(self):
        """Whether the negotiation has concluded, regardless of outcome."""
        return self.started and (
            self.broken or self.timedout or (self.agreement is not None)
        )

    @property
    def completed(self):
        """Alias for `ended`. Whether the negotiation has concluded."""
        return self.started and (
            self.broken or self.timedout or (self.agreement is not None)
        )

    @property
    def done(self):
        """Alias for `ended`. Whether the negotiation has concluded."""
        return self.started and (
            self.broken or self.timedout or (self.agreement is not None)
        )

    @property
    def ended_or_never_started(self):
        """Whether the mechanism will do no further work, however it got there.

        Use this -- not `ended` -- to decide whether to keep stepping a mechanism.
        `ended` deliberately implies `started`, so it stays False forever for a
        negotiation that stopped before starting, and a caller polling `not ended`
        would step such a mechanism indefinitely.

        Two cases reach here without `started`: the mechanism gave up for lack of
        negotiators (`ended_without_starting`), and a step/time limit was already
        exceeded at the first step (`timedout`).
        """
        return (
            self.ended
            or self.ended_without_starting
            or self.broken
            or self.timedout
            or (self.agreement is not None)
        )

    def keys(self):
        """Returns the field names of the mechanism state."""
        return self.__dict__.keys()

    def values(self):
        """Returns the field values of the mechanism state."""
        return self.__dict__.values()

    def asdict(self):
        """Converts the outcome to a dict containing all fields"""
        return _fast_asdict(self)

    def __getitem__(self, item):
        """Makes the outcome type behave like a dict"""
        return getattr(self, item)

    def __deepcopy__(self, memo=None):
        """Returns an independent snapshot of the state, much faster than a
        generic ``deepcopy``.

        ``Mechanism.state4history`` deep-copies the current state once per
        negotiation round to store an immutable history entry, so this is a hot
        path. A full ``copy.deepcopy`` is dominated by Python's per-node
        recursion overhead even though the state itself is small. Almost every
        field here is an immutable scalar/tuple that can be shared by reference;
        only the mutable containers need fresh copies, and their leaves are
        normally immutable (offers are tuples, ids are strings), so a shallow
        rebuild is enough to make the snapshot independent. Genuinely-nested
        objects (e.g. an ``OutcomeSpace`` in ``results`` or ``ThreadState`` in
        ``GBState.threads``) fall back to ``deepcopy``, so correctness holds for
        any subclass or future field.
        """
        if memo is None:
            memo = {}
        n = _fast_state_copy(self)
        memo[id(self)] = n
        for f in self.__attrs_attrs__:
            v = getattr(self, f.name)
            if type(v) in _IMMUTABLE_STATE_FIELD_TYPES:
                continue
            object.__setattr__(n, f.name, _copy_state_field(v, memo))
        return n


@define(frozen=True)
class NegotiatorDescriptor:
    """
    Keeps information about a negotiator. Mostly for use with controllers.
    """

    name: str
    """Name of this negotiator"""
    id: str
    """ID unique to this negotiator"""
    type: str
    """Type of the negotiator as a string"""


@define
class NegotiatorMechanismInterface:
    """All information of a negotiation visible to negotiators.

    The NMI provides negotiators with access to mechanism parameters and state. It supports
    per-negotiator time and step limits through a three-tier system:

    1. **Shared limits** (`shared_time_limit`, `shared_n_steps`): Apply to all negotiators
    2. **Private limits** (`private_time_limit`, `private_n_steps`): Apply to individual negotiators
    3. **Effective limits** (`time_limit`, `n_steps`): Computed as min(shared, private)

    The effective limits are what negotiators actually see and are used to calculate `relative_time`.
    This design allows different negotiators to have different time/step constraints while maintaining
    backward compatibility with code that doesn't use per-negotiator limits.

    Examples:
        Standard usage (all negotiators see same limits)::

            mechanism = SAOMechanism(time_limit=60, n_steps=100)
            # All negotiators see time_limit=60, n_steps=100

        Per-negotiator limits::

            mechanism = SAOMechanism(time_limit=60, n_steps=100)
            mechanism.add(negotiator1, time_limit=30)  # Sees time_limit=30 (stricter)
            mechanism.add(
                negotiator2, time_limit=90
            )  # Sees time_limit=60 (shared is stricter)
            mechanism.add(negotiator3)  # Sees time_limit=60 (no private limit)
    """

    id: str
    """Mechanism session ID. That is unique for all mechanisms"""
    n_outcomes: int | float
    """Number of outcomes which may be `float('inf')` indicating infinity"""
    outcome_space: OutcomeSpace
    """Negotiation agenda as as an `OutcomeSpace` object. The most common type is `CartesianOutcomeSpace` which represents the cartesian product of a list of issues"""
    shared_time_limit: float
    """The shared time limit in seconds for this negotiation session. Applies to all negotiators. inf indicates infinity"""
    shared_n_steps: int | None
    """The shared allowed number of steps for this negotiation. Applies to all negotiators. None indicates infinity"""
    private_time_limit: float
    """The private time limit in seconds for this negotiator. inf indicates infinity. Set via Mechanism.add(time_limit=...)"""
    private_n_steps: int | None
    """The private allowed number of steps for this negotiator. None indicates infinity. Set via Mechanism.add(n_steps=...)"""
    pend: float
    """The probability that the negotiation times out at every step. Must be less than one. If <= 0, it is ignored"""
    pend_per_second: float
    """The probability that the negotiation times out every second. Must be less than one. If <= 0, it is ignored"""
    step_time_limit: float
    """The time limit in seconds for each step of this negotiation session. None indicates infinity"""
    negotiator_time_limit: float
    """The time limit in seconds to wait for negotiator responses of this negotiation session. None indicates infinity"""
    dynamic_entry: bool
    """Whether it is allowed for negotiators to enter/leave the negotiation after it starts"""
    max_n_negotiators: int | None
    """Maximum allowed number of negotiators in the session. None indicates no limit"""
    _mechanism: Mechanism = field(alias="_mechanism", repr=False)
    """A reference to the mechanism. MUST NEVER BE USED BY NEGOTIATORS. **must be treated as a private member**"""
    annotation: dict[str, Any] = field(factory=dict)
    """An arbitrary annotation as a `dict[str, Any]` that is always available for all negotiators"""
    time_limit: float = field(init=False)
    """The effective time limit in seconds for this negotiator. Computed as min(shared_time_limit, private_time_limit) in __attrs_post_init__"""
    n_steps: int | None = field(init=False)
    """The effective allowed number of steps for this negotiator. Computed as min(shared_n_steps, private_n_steps) in __attrs_post_init__"""

    def __attrs_post_init__(self):
        """Post-initialization to validate fields."""
        object.__setattr__(
            self, "time_limit", min(self.shared_time_limit, self.private_time_limit)
        )
        if self.shared_n_steps is None:
            object.__setattr__(self, "n_steps", self.private_n_steps)
        elif self.private_n_steps is None:
            object.__setattr__(self, "n_steps", self.shared_n_steps)
        else:
            object.__setattr__(
                self, "n_steps", min(self.shared_n_steps, self.private_n_steps)
            )

    #     def __copy__(self):
    #         return NegotiatorMechanismInterface(**vars(self))
    #
    #     def __deepcopy__(self, memodict={}):
    #         d = {k: deepcopy(v, memo=memodict) for k, v in vars(self).items()}
    #         if "_mechanism" in d.keys():
    #             del d["_mechanism"]
    #         return NegotiatorMechanismInterface(**d)
    #

    @property
    def estimated_n_steps(self) -> int:
        """Return an estimate of the number of steps for this negotiation."""
        estimates: list[int] = []
        if self.n_steps is not None:
            estimates.append(self.n_steps)
        if self.pend is not None:
            estimates.append(int(1 / self.pend + 0.5))
        if self.pend_per_second is not None:
            time_limit = 1 / self.pend
            estimates.append(int(time_limit * self.state.step / self.state.time + 0.5))
        if self.time_limit is not None:
            estimates.append(int(self.state.step / self.state.relative_time + 0.5))
        return min(estimates)

    @property
    def estimated_time_limit(self) -> float:
        """Return an estimate of the number of seconds for this negotiation."""
        estimates: list[float] = []
        if self.time_limit is not None:
            estimates.append(self.time_limit)
        if self.n_steps is not None:
            estimates.append(self.n_steps / self.state.relative_time)
        if self.pend_per_second is not None:
            estimates.append(int(1 / self.pend_per_second + 0.5))
        if self.pend is not None:
            n_steps = 1 / self.pend
            estimates.append(int(n_steps * self.state.time / self.state.step + 0.5))
        return min(estimates)

    @property
    def cartesian_outcome_space(self) -> CartesianOutcomeSpace:
        """
        Returns the `outcome_space` as a `CartesianOutcomeSpace` or raises a `ValueError` if that was not possible.

        Remarks:

            - Useful for negotiators that only work with `CartesianOutcomeSpace` s (i.e. `GeniusNegotiator` )
        """
        from negmas.outcomes import CartesianOutcomeSpace

        if not isinstance(self.outcome_space, CartesianOutcomeSpace):
            raise ValueError(
                f"{self.outcome_space} is of type {self.outcome_space.__class__.__name__} and cannot be cast as a `CartesianOutcomeSpace`"
            )
        return self.outcome_space

    def discrete_outcome_space(
        self, levels: int = 5, max_cardinality: int = 10_000_000_000
    ) -> EnumerableOutcomeSpace:
        """
        Returns a stable discrete version of the given outcome-space
        """
        return self._mechanism.discrete_outcome_space(levels, max_cardinality)

    @property
    def params(self):
        """Returns the parameters used to initialize the mechanism."""
        return self._mechanism.params

    @property
    def action_constraints(self) -> tuple:
        """The `ActionConstraint` objects every action must satisfy."""
        return self._mechanism.action_constraints

    def is_valid_action(self, action: Any, negotiator_id: str) -> bool:
        """Whether ``action`` by ``negotiator_id`` satisfies all action constraints."""
        return self._mechanism.is_valid_action(action, negotiator_id)

    def random_outcome(self) -> Outcome:
        """A single random outcome."""
        return self._mechanism.random_outcome()

    def random_outcomes(self, n: int = 1) -> list[Outcome]:
        """
        A set of random outcomes from the outcome-space of this negotiation

        Args:
            n: number of outcomes requested

        Returns:

            list[Outcome]: list of `n` or less outcomes

        """
        return self._mechanism.random_outcomes(n=n)

    @property
    def atomic_steps(self) -> bool:
        """Whether steps in this mechanism are atomic (cannot be interrupted)."""
        return self._mechanism.atomic_steps

    def discrete_outcomes(
        self, max_cardinality: int | float = float("inf")
    ) -> Iterable[Outcome]:
        """
        A discrete set of outcomes that spans the outcome space

        Args:
            max_cardinality: The maximum number of outcomes to return. If None, all outcomes will be returned for discrete outcome-spaces

        Returns:

            list[Outcome]: list of `n` or less outcomes

        """
        return self._mechanism.discrete_outcomes(max_cardinality=max_cardinality)

    @property
    def issues(self) -> tuple[Issue, ...]:
        """The negotiation issues defining the outcome space dimensions.

        Returns:
            tuple[Issue, ...]: Tuple of Issue objects (e.g., price, quantity, delivery time)
        """
        os = self._mechanism.outcome_space
        if hasattr(os, "issues"):
            return os.issues  # type: ignore I am just checking that the attribute issues exists
        raise ValueError(
            f"{os} of type {os.__class__.__name__} has no issues attribute"
        )

    @property
    def outcomes(self) -> Iterable[Outcome] | None:
        """All outcomes for discrete outcome spaces or None for continuous outcome spaces. See `discrete_outcomes`"""
        from negmas.outcomes.protocols import EnumerableOutcomeSpace

        return (
            self._mechanism.outcome_space.enumerate()
            if isinstance(self._mechanism.outcome_space, EnumerableOutcomeSpace)
            else None
        )

    @property
    def participants(self) -> list[NegotiatorDescriptor]:
        """Information about all negotiators participating in this negotiation.

        Returns:
            list[NegotiatorDescriptor]: List of participant information including IDs and preferences
        """
        return self._mechanism.participants

    @property
    def state(self) -> MechanismState:
        """
        Access the current state of the mechanism.

        Remarks:

            - Whenever a method receives a `AgentMechanismInterface` object, it can always access the *current* state of the
              protocol by accessing this property.

        """
        return self._mechanism.state

    @property
    def history(self) -> list:
        """The full negotiation history of actions, offers, and responses.

        Returns:
            list: Chronological list of all negotiation events and actions
        """
        return self._mechanism.history

    @property
    def requirements(self) -> dict:
        """
        The protocol requirements

        Returns:
            - A dict of str/Any pairs giving the requirements
        """
        return self._mechanism.requirements

    @property
    def n_negotiators(self) -> int:
        """Syntactic sugar for state.n_negotiators"""
        return self.state.n_negotiators

    @property
    def genius_negotiator_ids(self) -> list[str]:
        """Gets the Java IDs of all negotiators (if the negotiator is not a GeniusNegotiator, its normal ID is returned)"""
        return self._mechanism.genius_negotiator_ids

    def genius_id(self, id: str | None) -> str | None:
        """Gets the Genius ID corresponding to the given negotiator if known otherwise its normal ID"""
        return self._mechanism.genius_id(id)

    @property
    def mechanism_id(self) -> str:
        """Gets the ID of the mechanism"""
        return self._mechanism.id

    @property
    def negotiator_ids(self) -> list[str]:
        """Gets the IDs of all negotiators"""
        return self._mechanism.negotiator_ids

    def negotiator_index(self, source: str) -> int:
        """Returns the negotiator index for the given negotiator. Raises an exception if not found"""
        indx = self._mechanism.negotiator_index(source)
        if indx is None:
            raise ValueError(f"No known index for negotiator {source}")
        return indx

    # @property
    # def negotiator_names(self) -> list[str]:
    #     """Gets the namess of all negotiators"""
    #     return self.mechanism.negotiator_names

    @property
    def agent_ids(self) -> list[str | None]:
        """Gets the IDs of all agents owning all negotiators"""
        return self._mechanism.agent_ids

    @property
    def agent_names(self) -> list[str | None]:
        """Gets the names of all agents owning all negotiators"""
        return self._mechanism.agent_names

    def keys(self):
        """Returns the field names of the NMI."""
        return self.__dict__.keys()

    def values(self):
        """Returns the field values of the NMI."""
        return self.__dict__.values()

    def asdict(self):
        """Converts the object to a dict containing all fields"""
        return asdict(self)

    def __getitem__(self, item):
        """Makes the NMI behave like a dict"""
        return getattr(self, item)

    def log_info(self, nid: str, data: dict[str, Any]) -> None:
        """Logs at info level"""
        self._mechanism.log(nid, level="info", data=data)

    def log_debug(self, nid: str, data: dict[str, Any]) -> None:
        """Logs at debug level"""
        self._mechanism.log(nid, level="debug", data=data)

    def log_warning(self, nid: str, data: dict[str, Any]) -> None:
        """Logs at warning level"""
        self._mechanism.log(nid, level="warning", data=data)

    def log_error(self, nid: str, data: dict[str, Any]) -> None:
        """Logs at error level"""
        self._mechanism.log(nid, level="error", data=data)

    def log_critical(self, nid: str, data: dict[str, Any]) -> None:
        """Logs at critical level"""
        self._mechanism.log(nid, level="critical", data=data)


TRACE_ELEMENT_MEMBERS = [
    "time",
    "relative_time",
    "step",
    "negotiator",
    "offer",
    "responses",
    "state",
    "text",
    "data",
]


TraceElement = namedtuple("TraceElement", TRACE_ELEMENT_MEMBERS)
"""An element of the trace returned by `full_trace` representing the history of the negotiation"""

AgentMechanismInterface = NegotiatorMechanismInterface
"""A **depricated** alias for `NegotiatorMechanismInterface`"""


class MechanismAction:
    """Defines a negotiation action"""


ReactiveStrategy = (
    Mapping[MechanismState, MechanismAction]
    | Callable[[MechanismState], MechanismAction]
)
"""Defines a negotiation strategy as a mapping from a mechanism state to an action"""
