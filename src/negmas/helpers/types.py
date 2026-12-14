#!/usr/bin/env python
"""
Datatypes that do not directly relate to negotiation.
"""

from __future__ import annotations

import builtins
import os
import sys
import functools
import importlib
import json
from collections.abc import MutableSet
from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum
from os import PathLike
from pathlib import Path
from types import FunctionType, LambdaType
from typing import Any, Callable, Iterable, Iterator, overload

import stringcase

__all__ = [
    "InsertionOrderedSet",
    "PathLike",
    "TYPE_START",
    "ReturnCause",
    "get_class",
    "restrict_types",
    "allowed_type_modules",
    "safe_mode_from_env",
    "SAFE_MODE_ENV",
    "UnsafeTypeError",
    "SAFE_BUILTIN_TYPES",
    "import_by_name",
    "get_full_type_name",
    "instantiate",
    "is_jsonable",
    "is_lambda_function",
    "is_partial_function",
    "is_lambda_or_partial_function",
    "is_type",
    "is_not_lambda_nor_partial_function",
]

TYPE_START = "__TYPE__:"

SAFE_BUILTIN_TYPES: frozenset[str] = frozenset(
    {
        "bool",
        "bytes",
        "complex",
        "dict",
        "float",
        "frozenset",
        "int",
        "list",
        "set",
        "str",
        "tuple",
    }
)
"""Builtin types that `get_class` may resolve while types are restricted."""

SAFE_MODE_ENV = "NEGMAS_SAFE_MODE"
"""Environment variable giving the default ``safe_mode`` (``1``/``true``/``yes``/
``on`` or ``0``/``false``/``no``/``off``)."""


def safe_mode_from_env(default: bool) -> bool:
    """The ``safe_mode`` to use when the caller did not pass one.

    Reads `SAFE_MODE_ENV` (``NEGMAS_SAFE_MODE``); returns ``default`` when it is not
    set or not recognized.
    """
    value = os.environ.get(SAFE_MODE_ENV, "").strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    return default


class _Unset:
    pass


_UNSET = _Unset()

_ALLOWED_TYPE_MODULES: ContextVar[tuple[str, ...] | None | _Unset] = ContextVar(
    "negmas_allowed_type_modules", default=_UNSET
)


class UnsafeTypeError(ValueError):
    """Raised when data names a type (or carries a pickled object) that is not
    allowed while types are restricted (see `restrict_types`)."""


def allowed_type_modules() -> tuple[str, ...] | None:
    """The packages `get_class` may resolve types from, or None if unrestricted."""
    value = _ALLOWED_TYPE_MODULES.get()
    return None if isinstance(value, _Unset) else value


def type_policy_is_set() -> bool:
    """Whether an enclosing `restrict_types` block decided the policy (either way)."""
    return not isinstance(_ALLOWED_TYPE_MODULES.get(), _Unset)


@contextmanager
def restrict_types(modules: Iterable[str] | None) -> Iterator[None]:
    """Restricts `get_class` (and so `negmas.serialization.deserialize`) to safe types.

    Within the block, a type name read from data resolves only to a class
    defined in one of ``modules`` (a package also allows its subpackages) or to one
    of `SAFE_BUILTIN_TYPES`. Anything else, as well as pickled objects inside the
    data, raises `UnsafeTypeError` before any module outside ``modules`` is imported
    and before anything is called. Use it whenever the data may come from someone
    else (e.g. a downloaded scenario).

    Args:
        modules: Packages or modules whose classes may be loaded, e.g.
            ``("negmas.outcomes", "negmas.preferences")``. ``None`` lifts any
            enclosing restriction (the old, unrestricted behaviour).
    """
    token = _ALLOWED_TYPE_MODULES.set(None if modules is None else tuple(modules))
    try:
        yield
    finally:
        _ALLOWED_TYPE_MODULES.reset(token)


def _in_modules(module: str, allowed: tuple[str, ...]) -> bool:
    return any(module == m or module.startswith(m + ".") for m in allowed)


def _check_allowed_module(module: str, name: str, allowed: tuple[str, ...]) -> None:
    if module == "builtins":
        if name not in SAFE_BUILTIN_TYPES:
            raise UnsafeTypeError(f"Refusing to load builtins.{name}")
        return
    if not _in_modules(module, allowed):
        raise UnsafeTypeError(
            f"Refusing to load {module}.{name}: types may only come from "
            f"{', '.join(allowed)}. Pass safe_mode=False (or add the package to the "
            "allowed modules) only if you trust the data."
        )


class ReturnCause(Enum):
    """ReturnCause implementation."""

    TIMEOUT = 0
    SUCCESS = 1
    FAILURE = 2


@overload
def get_full_type_name(t: None) -> None:
    """Get the fully qualified name of a type or None if input is None.

    Args:
        t: None value
    """
    ...


@overload
def get_full_type_name(t: str) -> str:
    """Get the fully qualified name of a type, returning string input as-is.

    Args:
        t: String type name to return unchanged

    Returns:
        str: The same string that was passed in
    """
    ...


@overload
def get_full_type_name(t: type[Any] | Callable) -> str:
    """Get the fully qualified name of a type or callable (module.ClassName).

    Args:
        t: Type or callable to get the full name of

    Returns:
        str: Fully qualified type name in format 'module.name'
    """
    ...


def get_full_type_name(t: type[Any] | Callable | str | None) -> str | None:
    """
    Gets the full type name of a type. You *should not* pass an instance to this function but it may just work.

    An exception is that if the input is of type `str` or if it is None, it will be returned as it is
    """
    if t is None or isinstance(t, str):
        return t
    if isinstance(t, functools.partial):
        t = t.func
    if not hasattr(t, "__module__") and not hasattr(t, "__name__"):
        t = type(t)
    # if t.__module__ in ("__main__", "__mp_main__"):
    #     return t.__name__
    return t.__module__ + "." + t.__name__  # type: ignore


def import_by_name(full_name: str) -> Any:
    """Imports something form a module using its full name"""
    if not isinstance(full_name, str):
        return full_name
    modules: list[str] = []
    parts = full_name.split(".")
    modules = parts[:-1]
    module_name = ".".join(modules)
    item_name = parts[-1]
    if len(modules) < 1:
        raise ValueError(
            f"Cannot get the object {item_name} in module {module_name}  (modules {modules})"
        )
    module = importlib.import_module(module_name)
    return getattr(module, item_name)


RENAMED_CLASSES: dict[str, str] = {
    "DiscreteOutcomeSpace": "EnumerableOutcomeSpace",
    "DiscreteCartesianOutcomeSpace": "EnumerableCartesianOutcomeSpace",
}
"""Old class name -> new one. Stored files using an old name still load (with a
warning) until the old names are removed."""


def get_class(
    class_name: str | type,
    module_name: str | None = None,
    scope: dict | None = None,
    allow_nonstandard_names=False,
    extra_modules: tuple[str, ...] = tuple(),
    extra_paths: tuple[str | Path, ...] = tuple(),
) -> type:
    """Imports and creates a class object for the given class name"""

    for p in extra_paths:
        sys.path.append(str(p))
    for module in extra_modules:
        importlib.import_module(module)
    if not isinstance(class_name, str):
        return class_name

    # If the class is in the main module just load it directly
    # if "." not in class_name:
    #     for module_name in ("__main__", "__mp_main__"):
    #         try:
    #             module = importlib.import_module(module_name)
    #         except Exception:
    #             module = None
    #         if module:
    #             try:
    #                 t = getattr(module, class_name)
    #                 if t:
    #                     return t
    #             except Exception:
    #                 pass
    #     else:
    #         try:
    #             return eval(class_name)
    #         except Exception:
    #             raise ValueError(f"Cannot get the class {class_name} in main module")

    # remove explicit type annotation in the string. Used when serializing
    while class_name.startswith(TYPE_START):
        class_name = class_name[len(TYPE_START) :]

    modules: list[str] = []

    if module_name is not None:
        modules = module_name.split(".")
    modules += class_name.split(".")
    if len(modules) < 1:
        raise ValueError(
            f"Cannot get the class {class_name} in module {module_name}  (modules {modules})"
        )
    if not class_name.startswith("builtins") or allow_nonstandard_names:
        class_name = stringcase.pascalcase(modules[-1])
    else:
        class_name = modules[-1]
    if class_name in RENAMED_CLASSES:
        from negmas.warnings import NegmasDeprecationWarning, warn

        new_name = RENAMED_CLASSES[class_name]
        warn(
            f"Loading the deprecated class name {class_name}: it is now {new_name}. "
            "Saving again writes the new name.",
            NegmasDeprecationWarning,
            stacklevel=2,
        )
        class_name = new_name
    allowed = allowed_type_modules()
    if len(modules) < 2:
        if allowed is not None:
            if class_name in SAFE_BUILTIN_TYPES:
                return getattr(builtins, class_name)
            raise UnsafeTypeError(
                f"Refusing to load {class_name!r}: types must be fully qualified"
            )
        return eval(class_name, scope)
    module_name = ".".join(modules[:-1])
    if allowed is not None and not any(
        m.startswith(module_name + ".") for m in allowed
    ):
        # a parent package of an allowed one (e.g. ``negmas``) may re-export the
        # allowed classes; the class itself is checked after the lookup
        _check_allowed_module(module_name, class_name, allowed)
    module = importlib.import_module(module_name)
    result = getattr(module, class_name)
    if allowed is not None:
        if not isinstance(result, type):
            raise UnsafeTypeError(
                f"Refusing to load {module_name}.{class_name}: not a class"
            )
        _check_allowed_module(result.__module__, result.__name__, allowed)
    return result


def instantiate(
    class_name: str | type | None,
    module_name: str | None = None,
    scope: dict | None = None,
    **kwargs,
) -> Any:
    """Imports and instantiates an object of a class"""
    if class_name is None:
        return None
    return get_class(class_name, module_name)(**kwargs)


def is_lambda_function(obj):
    """Checks if the given object is a lambda function"""
    return isinstance(obj, LambdaType) and obj.__name__ == "<lambda>"


def is_partial_function(obj):
    """Checks if the given object is a lambda function"""
    return isinstance(obj, functools.partial)


def is_lambda_or_partial_function(obj):
    """Checks if the given object is a lambda function or a partial function"""
    return is_lambda_function(obj) or is_partial_function(obj)


def is_type(obj):
    """Checks if the given object is a type converted to string"""
    return isinstance(obj, type)


def is_not_type(obj):
    """Checks if the given object is not a type converted to string"""
    return not is_type(obj)


def is_not_lambda_nor_partial_function(obj):
    """Checks if the given object is not a lambda function"""
    return isinstance(obj, FunctionType) and (
        obj.__name__ != "<lambda>" and not isinstance(obj, functools.partial)
    )


def is_jsonable(x):
    """Check if an object can be serialized to JSON.

    Args:
        x: Object to test for JSON compatibility

    Returns:
        bool: True if the object can be serialized to JSON, False otherwise
    """
    try:
        json.dumps(x)
        return True
    except Exception:
        return False


# class Proxy:
#     """A general proxy class."""
#
#     def __init__(self, obj):
#         self._obj = obj
#
#     def __getattr__(self, item):
#         return getattr(self._obj, item)

# class LazyInitializable:
#     """
#     Not used
#
#     Supports a set_params function that can be used for lazy initialization
#     """
#
#     def __init__(self) -> None:
#         super().__init__()
#
#     def set_params(self, **kwargs) -> None:
#         """Sets the attributes of the object.
#
#         This function can be used to set the attributes of any object to the
#         same values used in its construction which allows for lazy
#         initialization.
#
#         Args:
#             **kwargs: The parameters usually passed to the constructor as a dict
#
#         Example:
#
#             >>> class A(LazyInitializable):
#             ...     def __init__(self, a=None, b=None) -> None:
#             ...         super().__init__()
#             ...         self.a = a
#             ...         self.b = b
#
#             Now you can do the following::
#
#             >>> a = A()
#             >>> a.set_params(a=3, b=2)
#
#             which will be equivalent to:
#
#             >>> b = A(a=3, b=2)
#
#         Remarks:
#             - See ``adjust_params()`` for an example in which the constuctor needs to do more processing than just
#               assinging its inputs to instance members.
#
#         """
#         for k, v in kwargs.items():
#             setattr(self, k, v)
#         self.adjust_params()
#
#     def adjust_params(self) -> None:
#         """
#         Adjust the internal attributes following ``set_attributes()`` or construction using ``__init__()``.
#
#         This function needs to be implemented only if the constructor needs to
#         do some processing on the inputs other than assigning it to instance
#         attributes. In such case, move these adjustments to this function and
#         call it in the constructor.
#
#         Examples:
#
#             >>> class A(object):
#             ...     def __init__(self, a=None, b=None):
#             ...         self.a = a
#             ...         self.b = b if b is not None else []
#
#             should now be defined as follows:
#
#             >>> class A(LazyInitializable):
#             ...     def __init__(self, a, b):
#             ...         super().__init__()
#             ...         self.a = a
#             ...         self.b = b
#             ...         self.adjust_params()
#             ...
#             ...     def adjust_params(self):
#             ...         if self.b is None: self.b = []
#
#         Remarks:
#             - Remember to call `super().__init__()` first in your constructor and to call your `adjust_params()` by
#               the end of the constructor.
#             - The constructor should ONLY copy the parameters it receives to internal variables and then calls
#               `adjust_params()` if any more processing is needed. This makes it possible to use `set_params()` with
#               this object.
#             - You should **never** call `adjust_params()` directly anywhere.
#         """


class InsertionOrderedSet(MutableSet):
    """A set that iterates in insertion order.

    Python's ``set`` iterates in an order that depends on the hash of its
    elements. For strings (and objects hashed through strings) that hash is
    randomised per process (``PYTHONHASHSEED``), so iterating a ``set`` makes
    otherwise seeded simulations irreproducible across processes. This class
    is a drop-in replacement for the operations the simulation code needs.
    """

    __slots__ = ("_d",)

    def __init__(self, iterable=()):
        self._d = dict.fromkeys(iterable)

    def __contains__(self, x) -> bool:
        return x in self._d

    def __iter__(self):
        return iter(self._d)

    def __len__(self) -> int:
        return len(self._d)

    def add(self, value) -> None:
        self._d[value] = None

    def discard(self, value) -> None:
        self._d.pop(value, None)

    def remove(self, value) -> None:
        del self._d[value]

    def __repr__(self) -> str:
        return f"{type(self).__name__}({list(self._d)!r})"
