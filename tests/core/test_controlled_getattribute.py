"""`ControlledNegotiator.__getattribute__`'s fast path resolves every attribute
exactly like the generic (``super()``-based) delegation it short-cuts."""

from __future__ import annotations

import functools

import pytest

from negmas.negotiators.controlled import _PLAIN_GETATTRIBUTE, ControlledNegotiator
from negmas.sao import ControlledSAONegotiator, SAOController


class _Controller(SAOController):
    plain_value = 5
    none_value = None

    def custom_method(self, negotiator_id, x=1):
        return (negotiator_id, x)

    @property
    def a_property(self):
        return "prop"


class _Mixin:
    def __getattribute__(self, item):
        if item == "mixed":
            return "from mixin"
        return object.__getattribute__(self, item)


class _MixedNegotiator(ControlledSAONegotiator, _Mixin):
    pass


NAMES = [
    "id",
    "name",
    "nmi",
    "parent",
    "owner",
    "propose",
    "respond",
    "custom_method",
    "plain_value",
    "none_value",
    "a_property",
    "__class__",
    "__dict__",
    "_NamedObject__uuid",
    "_Negotiator__parent",
    "capabilities",
    "join",
    "on_negotiation_start",
    "does_not_exist",
    "",
    "mixed",
]


def _resolve(get, n, name):
    try:
        v = get(n, name)
    except AttributeError as e:
        return ("AttributeError", str(e))
    if isinstance(v, functools.partial):
        return ("partial", v.func, v.args, v.keywords)
    return ("value", v)


def _negotiators():
    c = _Controller()
    with_parent = c.create_negotiator()
    no_parent = ControlledSAONegotiator()
    mixed = _MixedNegotiator(parent=c)
    return [with_parent, no_parent, mixed]


@pytest.mark.parametrize("name", NAMES)
def test_controlled_getattribute_matches_generic_delegation(name):
    for n in _negotiators():
        fast = _resolve(getattr, n, name)
        slow = _resolve(ControlledNegotiator._delegating_getattribute, n, name)
        assert fast == slow, (type(n).__name__, name)


def test_controlled_getattribute_uses_super_when_mro_overrides_it():
    for n in _negotiators():
        _ = n.id
    assert _PLAIN_GETATTRIBUTE[ControlledSAONegotiator] is True
    assert _PLAIN_GETATTRIBUTE[_MixedNegotiator] is False
    mixed = _negotiators()[-1]
    assert mixed.mixed == "from mixin"


def test_controlled_getattribute_delegates_calls_to_parent():
    c = _Controller()
    n = c.create_negotiator()
    assert n.custom_method(x=3) == (n.id, 3)  # type: ignore
    # non-callable attributes of the parent are not delegated
    assert not hasattr(n, "plain_value")


class _StrSub(str):
    pass


def test_controlled_getattribute_str_subclass_names():
    for n in _negotiators():
        for name in ("propose", "id", "_NamedObject__uuid"):
            assert _resolve(getattr, n, _StrSub(name)) == _resolve(
                ControlledNegotiator._delegating_getattribute, n, name
            )
