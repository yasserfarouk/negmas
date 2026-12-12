"""Tests for InsertionOrderedSet (hash-order independent iteration)."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from negmas.helpers.types import InsertionOrderedSet


def test_iterates_in_insertion_order_and_behaves_like_a_set():
    s = InsertionOrderedSet(["c", "a", "b", "a"])
    assert list(s) == ["c", "a", "b"]
    s.add("d")
    s.add("c")
    assert list(s) == ["c", "a", "b", "d"]
    s.remove("a")
    s.discard("zz")
    assert list(s) == ["c", "b", "d"] and len(s) == 3 and "b" in s and "a" not in s
    with pytest.raises(KeyError):
        s.remove("a")


def test_order_does_not_depend_on_pythonhashseed():
    code = "from negmas.helpers.types import InsertionOrderedSet as S; print(list(S(['x%d' % i for i in range(50)])))"
    outs = {
        subprocess.run(
            [sys.executable, "-c", code],
            env=os.environ | {"PYTHONHASHSEED": h},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for h in ("1", "2")
    }
    assert len(outs) == 1
