"""Negotiators that delegate behavior to a parent controller."""

from __future__ import annotations

import functools
import types
from typing import Callable

from .negotiator import Negotiator

__all__ = ["ControlledNegotiator"]

#: Attribute names that must resolve on the negotiator itself rather than being
#: delegated to the parent controller. A frozenset gives O(1) membership for
#: this very hot ``__getattribute__`` path (called on every attribute access).
_NOT_DELEGATED = frozenset(
    (
        "id",
        "name",
        "on_preferences_changed",
        "has_preferences",
        "preferences",
        "ufun",
        "opponent_ufun",
        "reserved_value",
        "nmi",
        "ami",
        "owner",
        "annotation",
        "private_info",
        "parent",
        "capabilities",
    )
)


#: Exact types that are always instances of ``typing.Callable`` (they define
#: ``__call__``), so ``__getattribute__`` can skip the slow ABC instance check.
_ALWAYS_CALLABLE_TYPES = frozenset(
    (types.MethodType, types.FunctionType, types.BuiltinMethodType, functools.partial)
)

_object_getattribute = object.__getattribute__

#: Per concrete class: True when ``super().__getattribute__`` inside
#: `ControlledNegotiator` resolves to ``object.__getattribute__`` (no class after
#: it in the MRO overrides it), so it can be called directly.
_PLAIN_GETATTRIBUTE: dict[type, bool] = {}


def _uses_object_getattribute(cls: type) -> bool:
    mro = cls.__mro__
    for base in mro[mro.index(ControlledNegotiator) + 1 :]:
        if "__getattribute__" in base.__dict__:
            return base.__dict__["__getattribute__"] is _object_getattribute
    return False


class ControlledNegotiator(Negotiator):
    """
    A negotiator that can be used to pass all method calls to a parent (Controller).

    It uses magic dunder methods to implement a general way of passing calls to the parent. This method is slow.

    It is recommended to implement a `ControlledNegotiator` for each mechanism that does this passing explicitly which
    will be much faster.

    For an example, see the implementation of `ControlledSAONegotiator` .

    """

    def __getattribute__(self, item):
        """getattribute  .

        Args:
            item: Item.
        """
        cls = type(self)
        try:
            plain = _PLAIN_GETATTRIBUTE[cls]
        except KeyError:
            plain = _PLAIN_GETATTRIBUTE[cls] = _uses_object_getattribute(cls)
        if not plain or type(item) is not str:
            return ControlledNegotiator._delegating_getattribute(self, item)
        # Same logic as `_delegating_getattribute` with ``super().__getattribute__``
        # replaced by the ``object.__getattribute__`` it resolves to.
        if item[:1] == "_" or item in _NOT_DELEGATED:
            return _object_getattribute(self, item)
        d = _object_getattribute(self, "__dict__")
        parent = d.get("_Negotiator__parent", None)
        if parent is None:
            return _object_getattribute(self, item)
        attr = getattr(parent, item, None)
        if attr is None:
            return _object_getattribute(self, item)
        if type(attr) in _ALWAYS_CALLABLE_TYPES or isinstance(attr, Callable):
            return functools.partial(attr, negotiator_id=d["_NamedObject__uuid"])
        return _object_getattribute(self, item)

    def _delegating_getattribute(self, item):
        if item.startswith("_") or item in _NOT_DELEGATED:
            return super(ControlledNegotiator, self).__getattribute__(item)
        parent = (
            super(ControlledNegotiator, self)
            .__getattribute__("__dict__")
            .get("_Negotiator__parent", None)
        )
        if parent is None:
            return super(ControlledNegotiator, self).__getattribute__(item)
        attr = getattr(parent, item, None)
        if attr is None:
            return super(ControlledNegotiator, self).__getattribute__(item)
        if isinstance(attr, Callable):
            return functools.partial(
                attr,
                negotiator_id=super(ControlledNegotiator, self).__getattribute__(
                    "__dict__"
                )["_NamedObject__uuid"],
            )
        return super(ControlledNegotiator, self).__getattribute__(item)
