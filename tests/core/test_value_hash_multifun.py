"""Random GLA/GPA ufuns are reproducible across processes and load in safe mode."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from negmas import make_issue, make_os
from negmas.inout import Scenario
from negmas.preferences import GLAUtilityFunction, GPAUtilityFunction
from negmas.preferences.value_fun import ValueHashMultiFun

BIG = make_os(
    [make_issue(20, "i"), make_issue(15, "j"), make_issue(["a", "b", "c", "d"], "k")],
    name="big",
)


def test_value_hash_multifun_matches_old_lambdas_on_numbers():
    """For numbers the values equal the lambdas it replaced (hash(int) is fixed)."""
    xs = [(3, 5), (0, 19, 7), (-4, 2), (1.5, 2.5)]
    for x in xs:
        assert ValueHashMultiFun(modulus=100, divisor=100.0)(x) == (
            sum(hash(v) % 100 for v in x) / 100.0 + 0
        )
        assert ValueHashMultiFun(modulus=10, numeric_as_is=True, mean=True)(x) == (
            sum(float(v) for v in x) / len(x) + 0
        )
        assert ValueHashMultiFun(modulus=100, absolute=True, divisor=100.0, offset=0.1)(
            x
        ) == (abs(sum(hash(v) % 100 for v in x)) / 100.0 + 0.1 + 0)
        assert ValueHashMultiFun(
            modulus=10, numeric_as_is=True, mean=True, absolute=True, offset=0.1
        )(x) == (abs(sum(float(v) for v in x)) / len(x) + 0.1 + 0)


def test_value_hash_multifun_strings_are_stable():
    f = ValueHashMultiFun(modulus=10, numeric_as_is=True, mean=True)
    code = (
        "from negmas.preferences.value_fun import ValueHashMultiFun as F;"
        "print(F(modulus=10, numeric_as_is=True, mean=True)(('a', 3, 'xyz')))"
    )
    outs = {
        subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=os.environ | {"PYTHONHASHSEED": seed},
            check=True,
        ).stdout.strip()
        for seed in ("1", "2", "3")
    }
    assert outs == {repr(f(("a", 3, "xyz")))}


@pytest.mark.parametrize("cls", [GLAUtilityFunction, GPAUtilityFunction])
@pytest.mark.parametrize("seed", range(4))
def test_value_hash_multifun_random_ufuns_reload_identically(cls, seed, tmp_path):
    u = cls.random(outcome_space=BIG, seed=seed)
    Scenario(outcome_space=BIG, ufuns=(u,)).to_yaml(tmp_path / "s")
    for safe in (True, False):
        s = Scenario.load(tmp_path / "s", safe_mode=safe)
        assert s is not None
        for o in list(BIG.enumerate())[::37]:
            assert s.ufuns[0](o) == pytest.approx(u(o))


def test_value_hash_multifun_serializes_as_data():
    f = ValueHashMultiFun(modulus=7, absolute=True, offset=0.5)
    d = f.to_dict()
    assert json.loads(json.dumps(d))  # plain data, no pickles
    assert ValueHashMultiFun.from_dict(d)(("q", 4)) == f(("q", 4))
