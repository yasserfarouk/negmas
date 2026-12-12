"""`World._make_negotiation_record` flattens annotations exactly like `to_flat_dict`,
also through its fast path for already-flat annotations."""

from __future__ import annotations

import random

import numpy as np
import pytest

from negmas.serialization import to_flat_dict
from negmas.situated.world import _flat_annotation

CASES = [
    {"a": 1, "b": "x", "c": 1.5, "d": True, "e": None},
    {"x": float("nan"), "y": float("inf"), "z": -0.0, "w": -float("inf")},
    {"big": 2**63, "bigger": 2**70, "neg": -(2**63) - 1, "zero": 0},
    {"s": "", "u": "üñí", "dots.in.key": 1, "under_score": 2},
    {"b1": False, "b2": True, "n": None},
    {"f": 1.0, "i": 1},
    # not flat: must go through to_flat_dict
    {"_private": 1, "a": 2},
    {"__python_class__": "x", "a": 2},
    {"id": 1, "_NamedObject__uuid": "u"},
    {"a": {"b": 3}},
    {"a_b": 1, "a": {"b": 2}},
    {"l": [1, 2], "t": (1, 2)},
    {1: "int key"},
    {"n": np.int64(3)},
    {"f": np.float64(1.5)},
    {"b": np.bool_(True)},
    {"by": b"bytes"},
    {"c": 1 + 2j},
]


def _same(a, b):
    assert list(a) == list(b)
    for k in a:
        va, vb = a[k], b[k]
        assert type(va) is type(vb), (k, va, vb)
        if isinstance(va, float) and va != va:
            assert vb != vb
        else:
            assert va == vb, (k, va, vb)


def _outcome(fn, x):
    try:
        return ("ok", fn(x))
    except Exception as e:  # noqa: BLE001
        return ("raised", type(e))


@pytest.mark.parametrize("annotation", CASES, ids=range(len(CASES)))
def test_flat_annotation_matches_to_flat_dict(annotation):
    expected = _outcome(to_flat_dict, dict(annotation))
    got = _outcome(_flat_annotation, dict(annotation))
    assert got[0] == expected[0]
    if got[0] == "ok":
        _same(got[1], expected[1])
    else:
        assert got[1] is expected[1]


def test_flat_annotation_matches_to_flat_dict_random():
    rng = random.Random(0)
    values = [None, True, False, 0, -1, 7, 2**40, 0.5, -2.25, 1e300, "", "abc", "1"]
    for _ in range(300):
        n = rng.randint(1, 8)
        keys = rng.sample([f"k{i}" for i in range(20)] + ["seller", "buyer"], n)
        d = {k: rng.choice(values) for k in keys}
        _same(_flat_annotation(d), to_flat_dict(d))


def test_flat_annotation_returns_a_new_dict():
    d = {"a": 1}
    r = _flat_annotation(d)
    assert r == d and r is not d


def test_flat_annotation_empty_like_to_flat_dict():
    assert _outcome(_flat_annotation, {}) == _outcome(to_flat_dict, {})
