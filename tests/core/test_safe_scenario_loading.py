"""Loading a scenario someone else wrote must not run code from its files (#122)."""

from __future__ import annotations

import pickle
import shutil
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import cloudpickle
import pytest
import yaml

from negmas import make_issue, make_os
from negmas.helpers.types import get_class
from negmas.inout import Scenario
from negmas.preferences import LinearAdditiveUtilityFunction as LAUFun
from negmas.preferences import LinearUtilityFunction
from negmas.serialization import (
    LAMBDA_START,
    SCENARIO_TYPE_MODULES,
    UnsafeTypeError,
    deserialize,
    restrict_types,
)


def _touch(marker: Path) -> list[str]:
    """A command that creates ``marker``, on every OS (no shell needed)."""
    return [sys.executable, "-c", f"open({str(marker)!r}, 'w').close()"]


@pytest.fixture(autouse=True)
def _default_safe_mode(monkeypatch):
    """These tests check the defaults, so NEGMAS_SAFE_MODE must not be set."""
    monkeypatch.delenv("NEGMAS_SAFE_MODE", raising=False)


def _domain_file(folder: Path) -> Path:
    return folder / "deal.yml"


@pytest.fixture
def scenario(tmp_path) -> Path:
    os_ = make_os(
        [make_issue(10, "price"), make_issue(["a", "b", "c"], "color")], name="deal"
    )
    ufuns = (
        LAUFun.random(os_, reserved_value=0.0),
        LAUFun.random(os_, reserved_value=0.0),
    )
    folder = tmp_path / "benign"
    Scenario(outcome_space=os_, ufuns=ufuns).to_yaml(folder)
    return folder


def _tamper(scenario: Path, tmp_path: Path, extra) -> Path:
    folder = tmp_path / "shared"
    shutil.copytree(scenario, folder)
    domain = _domain_file(folder)
    d = yaml.safe_load(domain.read_text())
    d["notes"] = extra
    domain.write_text(yaml.safe_dump(d, sort_keys=False))
    return folder


def _wait_for(marker: Path) -> bool:
    time.sleep(0.5)
    return marker.exists()


def test_safe_scenario_loading_benign_scenario_loads(scenario):
    s = Scenario.load(scenario)
    assert s is not None
    assert len(s.ufuns) == 2


def test_safe_scenario_loading_refuses_code_in_type(scenario, tmp_path):
    """The proof of concept from the report: a nested node naming Popen."""
    marker = tmp_path / "poc.txt"
    evil = _tamper(
        scenario, tmp_path, {"type": "subprocess.Popen", "args": _touch(marker)}
    )
    with pytest.raises(UnsafeTypeError, match="subprocess.Popen"):
        Scenario.load(evil)
    assert not _wait_for(marker)


def test_safe_scenario_loading_unsafe_mode_keeps_old_behaviour(scenario, tmp_path):
    marker = tmp_path / "poc.txt"
    evil = _tamper(
        scenario, tmp_path, {"type": "subprocess.Popen", "args": _touch(marker)}
    )
    with pytest.raises(TypeError):
        Scenario.load(evil, safe_mode=False)
    assert _wait_for(marker)


def test_safe_scenario_loading_refuses_pickled_code(scenario, tmp_path):
    marker = tmp_path / "poc.txt"
    payload = LAMBDA_START + cloudpickle.dumps(partial(subprocess.run, _touch(marker)))
    evil = _tamper(scenario, tmp_path, payload)  # dumped as a !!binary value
    with pytest.raises(UnsafeTypeError):
        Scenario.load(evil)
    assert not _wait_for(marker)


def test_safe_scenario_loading_refuses_real_lambdas(scenario, tmp_path):
    payload = LAMBDA_START + cloudpickle.dumps(lambda x: x)
    evil = _tamper(scenario, tmp_path, payload)
    with pytest.raises(UnsafeTypeError):
        Scenario.load(evil)


def test_safe_scenario_loading_type_marker_strings_stay_strings():
    with restrict_types(SCENARIO_TYPE_MODULES):
        assert deserialize("__TYPE__:os.system") == "__TYPE__:os.system"


@pytest.mark.parametrize(
    "name",
    [
        "negmas.helpers.inout.load",  # allowed package? no; and a function
        "negmas.genius.bridge.GeniusBridge",
        "builtins.eval",
        "eval",
        "print",
    ],
)
def test_safe_scenario_loading_get_class_refuses(name):
    with restrict_types(SCENARIO_TYPE_MODULES):
        with pytest.raises(UnsafeTypeError):
            get_class(name)


def test_safe_scenario_loading_get_class_allows_scenario_types():
    with restrict_types(SCENARIO_TYPE_MODULES):
        assert get_class("negmas.LinearUtilityFunction") is LinearUtilityFunction
        assert get_class("builtins.float") is float


def test_safe_scenario_loading_restriction_is_scoped():
    with restrict_types(SCENARIO_TYPE_MODULES):
        pass
    assert get_class("pathlib.Path") is Path


def test_safe_scenario_loading_get_class_never_evals_in_safe_mode():
    with restrict_types(SCENARIO_TYPE_MODULES):
        with pytest.raises(UnsafeTypeError):
            get_class("__import__('os')")


def test_safe_scenario_loading_nested_from_dict_is_restricted():
    """Restrictions reach deserialize calls made inside from_dict methods."""
    d = {
        "type": "negmas.preferences.discounted.ExpDiscountedUFun",
        "discount": 0.9,
        "ufun": {"type": "subprocess.Popen", "args": "true"},
    }
    with restrict_types(SCENARIO_TYPE_MODULES):
        with pytest.raises(UnsafeTypeError, match="subprocess.Popen"):
            deserialize(d, python_class_identifier="type")


def test_safe_scenario_loading_allowed_modules_extends(scenario, tmp_path):
    evil = _tamper(scenario, tmp_path, {"type": "fractions.Fraction", "numerator": 1})
    with pytest.raises(UnsafeTypeError):
        Scenario.load(evil)
    # once the package is allowed the type resolves (the outcome space then
    # rejects the unknown key, as for any extra field)
    with pytest.raises(TypeError):
        Scenario.load(evil, allowed_modules=SCENARIO_TYPE_MODULES + ("fractions",))


def test_safe_scenario_loading_restricted_unpickler_allows_negmas_partials():
    from negmas.preferences.crisp.linear import _rand_mapping_normalized

    data = LAMBDA_START + pickle.dumps(
        partial(_rand_mapping_normalized, mx=9, mn=0, r=0.5)
    )
    with restrict_types(SCENARIO_TYPE_MODULES):
        f = deserialize(data)
    assert f(9) == pytest.approx(0.5)


def test_safe_scenario_loading_inner_deserialize_is_restricted():
    """A from_dict that calls deserialize itself is restricted too."""
    from negmas.preferences.discounted import ExpDiscountedUFun

    d = {"discount": 0.9, "ufun": {"type": "subprocess.Popen", "args": "true"}}
    with restrict_types(SCENARIO_TYPE_MODULES):
        with pytest.raises(UnsafeTypeError):
            ExpDiscountedUFun.from_dict(d, python_class_identifier="type")


def popen():
    return {"type": "subprocess.Popen", "args": "true"}


def fraction():
    return {"type": "fractions.Fraction", "numerator": 1}


@pytest.fixture
def no_safe_mode_env(monkeypatch):
    monkeypatch.delenv("NEGMAS_SAFE_MODE", raising=False)


def test_safe_scenario_loading_env_off_restores_old_loader(
    scenario, tmp_path, monkeypatch
):
    marker = tmp_path / "poc.txt"
    evil = _tamper(
        scenario, tmp_path, {"type": "subprocess.Popen", "args": _touch(marker)}
    )
    monkeypatch.setenv("NEGMAS_SAFE_MODE", "0")
    with pytest.raises(TypeError):
        Scenario.load(evil)
    assert _wait_for(marker)


def test_safe_scenario_loading_explicit_safe_mode_beats_env(
    scenario, tmp_path, monkeypatch
):
    evil = _tamper(scenario, tmp_path, popen())
    monkeypatch.setenv("NEGMAS_SAFE_MODE", "0")
    with pytest.raises(UnsafeTypeError):
        Scenario.load(evil, safe_mode=True)


def test_safe_scenario_loading_deserialize_unrestricted_by_default(no_safe_mode_env):
    """Generic deserialize keeps the old behaviour unless asked."""
    assert (
        deserialize(
            {"type": "fractions.Fraction", "numerator": 1},
            python_class_identifier="type",
        )
        == 1
    )


def test_safe_scenario_loading_deserialize_safe_mode_argument(no_safe_mode_env):
    with pytest.raises(UnsafeTypeError):
        deserialize(popen(), python_class_identifier="type", safe_mode=True)


def test_safe_scenario_loading_deserialize_env_on(monkeypatch):
    monkeypatch.setenv("NEGMAS_SAFE_MODE", "1")
    with pytest.raises(UnsafeTypeError):
        deserialize(popen(), python_class_identifier="type")
    # an explicit False still gives the old behaviour
    assert deserialize(fraction(), python_class_identifier="type", safe_mode=False) == 1


def test_safe_scenario_loading_deserialize_safe_mode_false_inside_block():
    with restrict_types(SCENARIO_TYPE_MODULES):
        assert (
            deserialize(fraction(), python_class_identifier="type", safe_mode=False)
            == 1
        )
        with pytest.raises(UnsafeTypeError):
            deserialize(fraction(), python_class_identifier="type")


def test_safe_scenario_loading_negmas_private_classes_load():
    """negmas saves some private classes (e.g. lifted list ufuns); safe mode keeps them."""
    from negmas.preferences.list_value_fun import _SumOfRecordFactors

    with restrict_types(SCENARIO_TYPE_MODULES):
        assert (
            get_class("negmas.preferences.list_value_fun._SumOfRecordFactors")
            is _SumOfRecordFactors
        )


def test_safe_scenario_loading_distribution_family_must_be_a_distribution():
    d = {"type": "negmas.helpers.prob.ScipyDistribution", "family": "describe"}
    with pytest.raises(UnsafeTypeError):
        deserialize(d, python_class_identifier="type", safe_mode=True)
    ok = {"type": "negmas.helpers.prob.ScipyDistribution", "family": "expon"}
    assert deserialize(ok, python_class_identifier="type", safe_mode=True).loc == 0.0
