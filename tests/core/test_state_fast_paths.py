"""The fast paths for copying and converting mechanism states give exactly the
results of the generic code they replace (``copy.copy``, ``copy.deepcopy`` and
``attrs.asdict``)."""

from __future__ import annotations

import copy
import copyreg
import random
from collections import namedtuple

import attrs
import numpy as np
import pytest
from attrs import define, field

from negmas import AspirationNegotiator, SAOMechanism, make_issue
from negmas.common import MechanismState, _fast_asdict, _fast_state_copy
from negmas.ga import GAState
from negmas.gb.common import GBState, ThreadState
from negmas.mt import MTState
from negmas.preferences import LinearAdditiveUtilityFunction as U
from negmas.sao.common import SAOState
from negmas.st import STState


@define
class _ExtraField(SAOState):
    extra: list = field(factory=list)


@define(slots=False)
class _WithDict(SAOState):
    extra: int = 0


@define
class _WithCopy(SAOState):
    def __copy__(self):
        return "custom copy"


@define
class _WithReduce(SAOState):
    def __reduce_ex__(self, protocol):
        return (_WithReduce, (), {"step": 99})


@define
class _WithGetstate(SAOState):
    def __getstate__(self):
        return {"step": 7}

    def __setstate__(self, state):
        object.__setattr__(self, "step", state["step"])


@define
class _Registered(SAOState):
    pass


copyreg.pickle(_Registered, lambda s: (_Registered, (), {"step": 42}))  # type: ignore

_STATE_CLASSES = [
    MechanismState,
    GBState,
    SAOState,
    STState,
    MTState,
    GAState,
    _ExtraField,
    _WithDict,
    _WithCopy,
    _WithReduce,
    _WithGetstate,
    _Registered,
]

#: classes that customise copying (``copy.copy`` must be used for them)
_CUSTOM_COPY = (_WithDict, _WithCopy, _WithReduce, _WithGetstate, _Registered)


def _populated(cls):
    s = cls()
    for name, v in (
        ("step", 3),
        ("time", 0.25),
        ("agreement", (1, "a")),
        ("current_offer", (1, "a")),
        ("new_offers", [("n1", (1, "a")), ("n2", None)]),
        ("new_data", [("n1", {"text": "hi"})]),
        ("left_negotiators", {"n3"}),
        ("threads", {"t": ThreadState(new_offer=(1,))}),
        ("extra", [1, 2]),
    ):
        if hasattr(s, name):
            object.__setattr__(s, name, v)
    if cls is _WithDict:
        s.dynamic = {"k": 1}  # type: ignore
    return s


def _snapshot(x):
    """Everything observable about a (copied) state, or the exception raised."""
    if isinstance(x, BaseException):
        return ("raised", type(x), str(x))
    if not isinstance(x, MechanismState):
        return ("value", x)
    values = []
    for f in attrs.fields(type(x)):
        try:
            values.append((f.name, getattr(x, f.name)))
        except AttributeError as e:
            values.append((f.name, ("missing", str(e))))
    return (type(x), values, getattr(x, "__dict__", None))


def _outcome(fn, *args):
    try:
        return fn(*args)
    except Exception as e:  # noqa: BLE001
        return e


@pytest.mark.parametrize("cls", _STATE_CLASSES, ids=lambda c: c.__name__)
def test_fast_state_copy_matches_copy_copy(cls):
    s = _populated(cls)
    expected, got = _outcome(copy.copy, s), _outcome(_fast_state_copy, s)
    assert _snapshot(got) == _snapshot(expected)
    if isinstance(got, MechanismState):
        assert got is not s
    if cls not in _CUSTOM_COPY:
        # a shallow copy shares the field values exactly like copy.copy
        for f in attrs.fields(cls):
            if hasattr(expected, f.name):
                assert getattr(got, f.name) is getattr(expected, f.name)


def test_fast_state_copy_shares_values_and_is_independent():
    s = _populated(SAOState)
    c = _fast_state_copy(s)
    for f in attrs.fields(SAOState):
        assert getattr(c, f.name) is getattr(s, f.name)
    object.__setattr__(c, "step", 1000)
    assert s.step == 3


@pytest.mark.parametrize("cls", _STATE_CLASSES, ids=lambda c: c.__name__)
def test_state_deepcopy_is_unchanged(cls, monkeypatch):
    import negmas.common as common

    s = _populated(cls)
    got = _outcome(copy.deepcopy, s)
    monkeypatch.setattr(common, "_fast_state_copy", copy.copy)
    expected = _outcome(copy.deepcopy, s)
    assert repr(_snapshot(got)) == repr(_snapshot(expected))
    if isinstance(got, MechanismState) and type(got) is cls:
        for name in ("new_offers", "new_data", "left_negotiators", "threads"):
            if hasattr(s, name) and hasattr(got, name):
                assert getattr(got, name) is not getattr(s, name)


def test_state_for_and_history_unchanged_against_copy_copy(monkeypatch):
    """A whole negotiation gives the same states/history with the fast copy."""
    import negmas.common as common
    import negmas.mechanisms as mechanisms

    def run():
        random.seed(1)
        np.random.seed(1)
        issues = [make_issue(5, "a"), make_issue(4, "b")]
        m = SAOMechanism(issues=issues, n_steps=20)
        for _ in range(3):
            m.add(
                AspirationNegotiator(),
                preferences=U.random(issues=issues, reserved_value=0.9),
            )
        seen = []
        while m.step().running:
            seen += [attrs.asdict(m.state_for(n)) for n in m.negotiators]
        hist = [attrs.asdict(h) for h in m.history]
        for d in seen + hist:
            d.pop("time"), d.pop("relative_time")
        text = repr((seen, hist, m.state.agreement, m.state.step))
        for i, n in enumerate(m.negotiators):
            text = text.replace(n.id, f"<negotiator {i}>")
        assert len(hist) > 3
        return text

    got = run()
    monkeypatch.setattr(common, "_fast_state_copy", copy.copy)
    monkeypatch.setattr(mechanisms, "_fast_state_copy", copy.copy)
    assert run() == got


def _sao_states():
    random.seed(0)
    np.random.seed(0)
    issues = [make_issue(5, "a"), make_issue(3, "b")]
    states = []
    for _ in range(3):
        m = SAOMechanism(issues=issues, n_steps=30)
        for _ in range(2):
            m.add(
                AspirationNegotiator(),
                preferences=U.random(issues=issues, reserved_value=0.6),
            )
        m.run()
        states += list(m.history) + [m.state]
        states += [m.state_for(n) for n in m.negotiators]
    return states


def test_fast_asdict_matches_attrs_on_real_states():
    states = _sao_states()
    assert states
    for s in states:
        a, b = _fast_asdict(s), attrs.asdict(s)
        assert a == b
        assert list(a) == list(b)
        assert all(type(a[k]) is type(b[k]) for k in a)
        assert s.asdict() == b


_NT = namedtuple("_NT", ["x", "y"])


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        3,
        2.5,
        float("nan"),
        "s",
        b"b",
        (1, (2, 3)),
        [(1, 2), [3, (4,)]],
        {1, 2},
        frozenset({"a"}),
        {"a": (1, 2), 3: [4]},
        {(1, 2): "tuple key"},
        {"nested": {"deeper": [(1, {"x": 2})]}},
        _NT(1, 2),
        np.int64(3),
        np.float64(1.5),
        [np.int64(1)],
        ThreadState(new_offer=(1,)),
        {"t": ThreadState()},
        range(3),
        1 + 2j,
    ],
)
def test_fast_asdict_matches_attrs_for_any_value(value):
    s = SAOState()
    for name in ("current_offer", "current_data", "results", "agreement"):
        object.__setattr__(s, name, value)
    a, b = _fast_asdict(s), attrs.asdict(s)
    assert repr(a) == repr(b)
    assert all(type(a[k]) is type(b[k]) for k in a)


def test_state_for_returns_independent_copies():
    issues = [make_issue(5, "a")]
    m = SAOMechanism(issues=issues, n_steps=5)
    for _ in range(2):
        m.add(AspirationNegotiator(), preferences=U.random(issues=issues))
    m.step()
    n = m.negotiators[0]
    a, b = m.state_for(n), m.state_for(n)
    assert a is not b and a is not m.state
    assert a == b
    object.__setattr__(a, "step", 999)
    assert m.state.step != 999 and b.step != 999


@pytest.mark.parametrize(
    "cls",
    [MechanismState, GBState, SAOState, STState, MTState, GAState, _ExtraField],
    ids=lambda c: c.__name__,
)
def test_fast_state_copy_takes_the_fast_path(cls, monkeypatch):
    import negmas.common as common

    s = _populated(cls)

    def fail(_):
        raise AssertionError("copy.copy used")

    monkeypatch.setattr(common._copy, "copy", fail)
    assert type(_fast_state_copy(s)) is cls


class _CountingDeepcopy:
    count = 0

    def __deepcopy__(self, memo):
        type(self).count += 1
        return self


class _RaisingDeepcopy:
    def __deepcopy__(self, memo):
        raise RuntimeError("cannot deepcopy")


@pytest.mark.parametrize(
    "value,plain",
    [
        (None, True),
        ((1, "a", 2.5), True),
        ([("n", (1, 2)), ("m", None)], True),
        ({"k": [1, {"x": (2,)}]}, True),
        ({1, 2}, True),
        ({(1, 2): "tuple key"}, False),
        (np.int64(1), False),
        ([np.float64(1.0)], False),
        (_CountingDeepcopy(), False),
        ({"k": _RaisingDeepcopy()}, False),
        (ThreadState(), False),
        (_NT(1, 2), False),
    ],
)
def test_deepcopy_is_unobservable_only_for_plain_data(value, plain):
    from negmas.common import _deepcopy_is_unobservable

    s = SAOState()
    object.__setattr__(s, "current_data", value)
    assert _deepcopy_is_unobservable(s) is plain


@pytest.mark.parametrize("cls", list(_CUSTOM_COPY), ids=lambda c: c.__name__)
def test_deepcopy_is_observable_for_classes_customising_copy(cls):
    from negmas.common import _deepcopy_is_unobservable

    assert not _deepcopy_is_unobservable(cls())


def _negotiation(mechanism_cls=SAOMechanism, seed=3):
    random.seed(seed)
    np.random.seed(seed)
    issues = [make_issue(6, "a"), make_issue(4, "b")]
    m = mechanism_cls(issues=issues, n_steps=25)
    for _ in range(2):
        m.add(
            AspirationNegotiator(),
            preferences=U.random(issues=issues, reserved_value=0.85),
        )
    return m


def _trace(m):
    text = repr(
        (
            [
                {k: v for k, v in attrs.asdict(h).items() if "time" not in k}
                for h in m.history
            ],
            m.state.agreement,
            m.state.step,
            m.state.timedout,
        )
    )
    for i, n in enumerate(m.negotiators):
        text = text.replace(n.id, f"<negotiator {i}>")
    return text


def test_skipping_the_unused_history_copy_changes_nothing(monkeypatch):
    import negmas.mechanisms as mechanisms

    m = _negotiation()
    m.run()
    got = _trace(m)
    # real SAO states do take the skip
    assert mechanisms._deepcopy_is_unobservable(m.state)
    assert all(mechanisms._deepcopy_is_unobservable(h) for h in m.history)
    monkeypatch.setattr(mechanisms, "_deepcopy_is_unobservable", lambda s: False)
    m = _negotiation()
    m.run()
    assert _trace(m) == got
    assert len(m.history) > 3


class _CountingMechanism(SAOMechanism):
    calls = 0

    @property
    def state4history(self):
        type(self).calls += 1
        return super().state4history


def test_overridden_state4history_is_still_called_every_time(monkeypatch):
    import negmas.mechanisms as mechanisms

    m = _negotiation(_CountingMechanism)
    m.run()
    fast_calls, _CountingMechanism.calls = _CountingMechanism.calls, 0
    monkeypatch.setattr(mechanisms, "_deepcopy_is_unobservable", lambda s: False)
    m = _negotiation(_CountingMechanism)
    m.run()
    assert fast_calls == _CountingMechanism.calls > 0


def test_unplain_state_values_are_still_deep_copied_at_step_start():
    _CountingDeepcopy.count = 0
    m = _negotiation()
    m.step()
    m._current_state.current_data = _CountingDeepcopy()  # type: ignore
    before = _CountingDeepcopy.count
    m.step()
    assert _CountingDeepcopy.count > before

    m = _negotiation()
    m.step()
    m._current_state.current_data = {"bad": _RaisingDeepcopy()}  # type: ignore
    with pytest.raises(RuntimeError, match="cannot deepcopy"):
        m.step()
