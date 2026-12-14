"""Safe mode must load benign data exactly like the old (unsafe) loader (#122).

Every case is loaded twice, with ``safe_mode=True`` and ``safe_mode=False``, through
three routes: generic `deserialize`, `deserialize` after a YAML text round trip,
and a full ``Scenario.to_yaml`` + ``Scenario.load``. Both modes must give the same
types, outcome spaces, reserved values and utilities for every outcome, or fail
with the same exception type.
"""

from __future__ import annotations

import copy
import inspect
import math
import random
import zlib
from functools import partial

import pytest

import negmas.preferences as P
from negmas import make_issue, make_os
from negmas.helpers.inout import dump, load
from negmas.helpers.prob import Distribution
from negmas.inout import Scenario
from negmas.preferences.base_ufun import BaseUtilityFunction
from negmas.preferences.value_fun import (
    AffineFun,
    ConstFun,
    CosFun,
    ExponentialFun,
    IdentityFun,
    LambdaFun,
    LinearFun,
    LogFun,
    PolynomialFun,
    QuadraticFun,
    SinFun,
    TableFun,
    TriangularFun,
)
from negmas.serialization import (
    SCENARIO_TYPE_MODULES,
    UnsafeTypeError,
    deserialize,
    serialize,
)

ID = "type"


# --------------------------------------------------------------------------- #
# outcome spaces
# --------------------------------------------------------------------------- #


def _spaces():
    return {
        "ints": make_os([make_issue(5, "a"), make_issue((2, 7), "b")], name="ints"),
        "cats": make_os(
            [make_issue(["x", "y", "z"], "c"), make_issue(["p", "q"], "d")], name="cats"
        ),
        "mixed": make_os(
            [make_issue(6, "price"), make_issue(["r", "g", "b"], "color")], name="mixed"
        ),
        "continuous": make_os(
            [make_issue((0.0, 1.0), "u"), make_issue((1.0, 5.0), "v")],
            name="continuous",
        ),
        "num_values": make_os(
            [make_issue([1, 3, 7], "n"), make_issue([0.5, 1.5], "m")], name="num_values"
        ),
        "single": make_os([make_issue(4, "only")], name="single"),
    }


SPACES = _spaces()


# --------------------------------------------------------------------------- #
# utility functions: every concrete class, built with random() where possible
# --------------------------------------------------------------------------- #


def _ufun_classes():
    seen, out = set(), []
    for _, c in inspect.getmembers(P, inspect.isclass):
        if (
            issubclass(c, BaseUtilityFunction)
            and not inspect.isabstract(c)
            and c not in seen
        ):
            seen.add(c)
            out.append(c)
    return sorted(out, key=lambda c: c.__name__)


def _try_random(cls, os_, **kwargs):
    attempts = (
        lambda: cls.random(outcome_space=os_, **kwargs),
        lambda: cls.random(issues=os_.issues, **kwargs),
        lambda: cls.random(os_, **kwargs),
        lambda: cls.random(os_.issues, **kwargs),
        lambda: cls.random(os_, reserved_value=0.0, **kwargs),
    )
    for a in attempts:
        try:
            u = a()
        except Exception:
            continue
        if isinstance(u, BaseUtilityFunction):
            if u.outcome_space is None:
                try:
                    u.outcome_space = os_
                except Exception:
                    continue
            return u
    return None


def _random_cases():
    cases = []
    for cls in _ufun_classes():
        for sname, os_ in SPACES.items():
            for extra in ({}, {"normalized": False}):
                random.seed(zlib.crc32(f"{cls.__name__}-{sname}-{extra}".encode()))
                u = _try_random(cls, os_, **extra)
                if u is None:
                    continue
                cases.append(
                    pytest.param(os_, (u,), id=f"{cls.__name__}-{sname}-{len(extra)}")
                )
    return cases


def _explicit_value_fun_cases():
    """LinearAdditive ufuns over numeric issues with each kind of value function."""
    os_ = SPACES["ints"]
    funs = {
        "affine": AffineFun(2.0, 1.0),
        "linear": LinearFun(0.5),
        "const": ConstFun(3.0),
        "identity": IdentityFun(),
        "quadratic": QuadraticFun(0.1, 0.2, 0.3),
        "polynomial": PolynomialFun((1.0, 0.5, 0.25)),
        "exponential": ExponentialFun(0.1),
        "log": LogFun(1.0, bias=2.0),
        "sin": SinFun(1.0),
        "cos": CosFun(1.0),
        "triangular": TriangularFun(0.0, 2.0, 4.0),
        "table": TableFun({i: i / 10 for i in range(2, 8)}),
        # what LinearAdditiveUtilityFunction.random pickles: a partial of a
        # negmas function, allowed in safe mode
        "negmas-partial": LambdaFun(
            partial(
                __import__(
                    "negmas.preferences.crisp.linear", fromlist=["x"]
                )._rand_mapping_normalized,
                mx=7,
                mn=2,
                r=0.7,
            )
        ),
    }
    cases = []
    for name, f in funs.items():
        # f gets issue "b" (values 2..7, all positive, so LogFun is defined)
        u = P.LinearAdditiveUtilityFunction(
            values=(TableFun({i: (i * 7 % 5) / 5 for i in range(5)}), f),
            weights=(0.6, 0.4),
            outcome_space=os_,
            reserved_value=0.25,
        )
        cases.append(pytest.param(os_, (u,), id=f"valuefun-{name}"))
    return cases


def _composite_cases():
    os_ = SPACES["mixed"]
    random.seed(7)
    a = P.LinearAdditiveUtilityFunction.random(os_, reserved_value=0.1)
    b = P.LinearAdditiveUtilityFunction.random(os_, reserved_value=0.2)
    lin = P.LinearUtilityFunction.random(issues=SPACES["ints"].issues)
    cases = [
        pytest.param(os_, (a, b), id="two-ufuns"),
        pytest.param(
            os_,
            (P.ExpDiscountedUFun(a, discount=0.9, outcome_space=os_),),
            id="exp-discounted",
        ),
        pytest.param(
            os_,
            (P.LinDiscountedUFun(b, cost=0.05, outcome_space=os_),),
            id="lin-discounted",
        ),
        pytest.param(
            os_,
            (P.WeightedUtilityFunction(ufuns=[a, b], weights=[0.3, 0.7]),),
            id="weighted",
        ),
        pytest.param(
            SPACES["ints"],
            (P.ConstUtilityFunction(0.5, outcome_space=SPACES["ints"]),),
            id="const",
        ),
        pytest.param(SPACES["ints"], (lin,), id="linear"),
        pytest.param(
            SPACES["ints"],
            (
                P.MappingUtilityFunction(
                    {o: float(sum(o)) for o in SPACES["ints"].enumerate()},
                    outcome_space=SPACES["ints"],
                ),
            ),
            id="mapping-tuple-keys",
        ),
        pytest.param(
            SPACES["cats"],
            (
                P.MappingUtilityFunction(
                    {o: float(len(o[0])) for o in SPACES["cats"].enumerate()},
                    outcome_space=SPACES["cats"],
                ),
            ),
            id="mapping-cats",
        ),
    ]
    return cases


ALL_CASES = _random_cases() + _explicit_value_fun_cases() + _composite_cases()


# --------------------------------------------------------------------------- #
# comparison
# --------------------------------------------------------------------------- #


def _value(x):
    if isinstance(x, Distribution):
        return ("dist", str(x))
    if x is None:
        return None
    try:
        f = float(x)
    except Exception:
        return ("other", repr(x))
    return ("nan",) if math.isnan(f) else round(f, 12)


def _outcomes(os_):
    if os_.is_enumerable() and os_.cardinality <= 500:
        return list(os_.enumerate())
    rng = random.Random(0)
    return [tuple(rng.uniform(i.min_value, i.max_value) for i in os_.issues)]


def _fingerprint(x, os_):
    """What both modes must agree on."""
    if isinstance(x, BaseUtilityFunction):
        return (
            type(x),
            _value(x.reserved_value),
            x.outcome_space == os_ if x.outcome_space is not None else None,
            tuple(_value(x(o)) for o in _outcomes(os_)),
        )
    if isinstance(x, Scenario):
        return (x.outcome_space == os_, tuple(_fingerprint(u, os_) for u in x.ufuns))
    return (type(x), repr(x))


def _run(fn):
    try:
        return ("ok", fn())
    except UnsafeTypeError as e:  # must never happen for benign data
        return ("unsafe", str(e))
    except Exception as e:
        return ("error", type(e).__name__)


def _compare(load, os_):
    unsafe = _run(lambda: _fingerprint(load(False), os_))
    safe = _run(lambda: _fingerprint(load(True), os_))
    assert safe[0] != "unsafe", f"safe mode refused benign data: {safe[1]}"
    assert safe == unsafe
    # both modes failing the same way would hide a broken case: require success
    assert unsafe[0] == "ok", f"the case does not load at all: {unsafe}"
    return unsafe


# --------------------------------------------------------------------------- #
# tests
# --------------------------------------------------------------------------- #


def test_safe_mode_equivalence_has_many_cases():
    assert len(ALL_CASES) > 60


@pytest.mark.parametrize("os_, ufuns", ALL_CASES)
def test_safe_mode_equivalence_deserialize(os_, ufuns):
    for u in ufuns:
        d = serialize(u, python_class_identifier=ID)
        _compare(
            lambda safe: deserialize(
                copy.deepcopy(d),
                python_class_identifier=ID,
                safe_mode=safe,
                allowed_modules=SCENARIO_TYPE_MODULES,
            ),
            os_,
        )


@pytest.mark.parametrize("os_, ufuns", ALL_CASES)
def test_safe_mode_equivalence_yaml_file(os_, ufuns, tmp_path):
    for i, u in enumerate(ufuns):
        path = tmp_path / f"u{i}.yml"
        dump(serialize(u, python_class_identifier=ID), path)
        _compare(
            lambda safe: deserialize(
                load(path),
                python_class_identifier=ID,
                safe_mode=safe,
                allowed_modules=SCENARIO_TYPE_MODULES,
            ),
            os_,
        )


@pytest.mark.parametrize("os_, ufuns", ALL_CASES)
def test_safe_mode_equivalence_scenario_files(os_, ufuns, tmp_path):
    folder = tmp_path / "s"
    Scenario(outcome_space=os_, ufuns=ufuns).to_yaml(folder)
    _compare(lambda safe: Scenario.load(folder, safe_mode=safe), os_)


def test_safe_mode_equivalence_outcome_spaces():
    for name, os_ in SPACES.items():
        d = serialize(os_, python_class_identifier=ID)
        safe = deserialize(copy.deepcopy(d), python_class_identifier=ID, safe_mode=True)
        unsafe = deserialize(
            copy.deepcopy(d), python_class_identifier=ID, safe_mode=False
        )
        assert safe == unsafe == os_, name


@pytest.mark.parametrize("safe", [True, False])
def test_safe_mode_equivalence_old_mapping_form_still_loads(safe):
    """Data in the old form (a ``mapping`` dict keyed by outcomes) still loads."""
    from negmas.helpers.prob import ScipyDistribution
    from negmas.preferences.value_fun import TableMultiFun

    os_ = SPACES["ints"]
    outcomes = list(os_.enumerate())
    table = {o: float(sum(o)) for o in outcomes}
    olds = [
        (
            {
                "type": "negmas.preferences.crisp.mapping.MappingUtilityFunction",
                "mapping": dict(table),
                "outcome_space": os_,
            },
            lambda x, o: x(o) == table[o],
        ),
        (
            {
                "type": "negmas.preferences.prob.mapping.ProbMappingUtilityFunction",
                "mapping": {
                    o: ScipyDistribution("uniform", loc=v, scale=1.0)
                    for o, v in table.items()
                },
                "outcome_space": os_,
            },
            lambda x, o: x(o).loc == table[o],
        ),
        (
            {
                "type": "negmas.preferences.value_fun.TableMultiFun",
                "mapping": dict(table),
            },
            lambda x, o: isinstance(x, TableMultiFun) and x(o) == table[o],
        ),
    ]
    for d, check in olds:
        x = deserialize(d, python_class_identifier=ID, safe_mode=safe)
        assert all(check(x, o) for o in outcomes), d["type"]
