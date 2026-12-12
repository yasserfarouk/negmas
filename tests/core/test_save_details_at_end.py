"""Tests for writing the world's detail tables once at the end of the simulation."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

import negmas.situated.world as world_module
from negmas.helpers.inout import load_table
from negmas.tests.test_situated import DummyAgent, DummyWorld

N_STEPS = 6
TABLES = ("simsteps", "negs", "actions")


def _world(folder: Path, fmt: str = "csv", **kwargs) -> DummyWorld:
    w = DummyWorld(
        n_steps=N_STEPS,
        log_folder=str(folder),
        storage_format=fmt,  # type: ignore
        **kwargs,
    )
    w.join(DummyAgent("A1"))
    w.join(DummyAgent("A2"))
    return w


def _files(folder: Path) -> dict[str, Path]:
    found = {}
    for name in TABLES:
        for ext in (".csv", ".parquet", ".csv.gz"):
            if (folder / f"{name}{ext}").exists():
                found[name] = folder / f"{name}{ext}"
    return found


def test_default_mode_still_writes_after_every_step(tmp_path):
    w = _world(tmp_path, save_details_at_end=False)
    w.step()
    assert set(_files(tmp_path)) == set(TABLES)
    assert len(load_table(_files(tmp_path)["simsteps"])) == 1


def test_at_end_mode_writes_nothing_until_the_end(tmp_path):
    w = _world(tmp_path, save_details_at_end=True)
    for _ in range(N_STEPS - 1):
        assert w.step()
        assert _files(tmp_path) == {}
    w.step()  # reaches n_steps: the simulation ends here
    files = _files(tmp_path)
    assert set(files) == set(TABLES)
    assert len(load_table(files["simsteps"])) == N_STEPS


@pytest.mark.parametrize("fmt", ["csv", "gzip", "parquet"])
def test_final_write_is_identical_to_the_per_step_writes(tmp_path, fmt):
    """save_details writes exactly what the last per-step write left on disk."""
    per_step = tmp_path / "per_step"
    w = _world(per_step, fmt, save_details_at_end=False)
    w.run()
    assert len(w._neg_info) > 0 and len(w._offer_info) > 0
    at_end = tmp_path / "at_end"
    at_end.mkdir()
    w._extra_folder = at_end
    w.save_details()
    a, b = _files(per_step), _files(at_end)
    assert set(a) == set(b) == set(TABLES)
    for name in TABLES:
        assert a[name].name == b[name].name
        if fmt == "csv":
            assert a[name].read_bytes() == b[name].read_bytes(), name
        else:
            assert load_table(a[name]).equals(load_table(b[name])), name  # type: ignore


@pytest.mark.parametrize("fmt", ["csv", "parquet"])
def test_at_end_run_matches_default_run_shape(tmp_path, fmt):
    results = {}
    for at_end in (False, True):
        folder = tmp_path / str(at_end)
        w = _world(folder, fmt, save_details_at_end=at_end)
        w.run()
        results[at_end] = {k: load_table(v) for k, v in _files(folder).items()}
    assert set(results[False]) == set(results[True]) == set(TABLES)
    for name in TABLES:
        old, new = results[False][name], results[True][name]
        assert list(old.columns) == list(new.columns), name
        assert len(old) == len(new), name


def test_run_writes_details_when_a_step_raises(tmp_path, monkeypatch):
    w = _world(tmp_path, save_details_at_end=True)
    calls = {"n": 0}
    original = DummyWorld._step

    def failing_step(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("boom")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(DummyWorld, "_step", failing_step)
    with pytest.raises(RuntimeError, match="boom"):
        w.run()
    files = _files(tmp_path)
    assert set(files) == set(TABLES)
    assert len(load_table(files["simsteps"])) == 2


def test_step_ending_on_time_limit_writes_details(tmp_path):
    w = _world(tmp_path, save_details_at_end=True)
    assert w.step()
    w.time_limit = 0.0  # the next step finds the simulation over
    assert not w.step()
    assert set(_files(tmp_path)) == set(TABLES)


def test_on_simulation_end_runs_once(tmp_path, monkeypatch):
    w = _world(tmp_path, save_details_at_end=True)
    n = {"saves": 0}
    original = DummyWorld.save_details

    def counting(self):
        n["saves"] += 1
        original(self)

    monkeypatch.setattr(DummyWorld, "save_details", counting)
    w.run()
    w.on_simulation_end()
    assert not w.step()
    assert n["saves"] == 1


def test_on_simulation_end_does_nothing_in_default_mode(tmp_path, monkeypatch):
    w = _world(tmp_path, save_details_at_end=False)
    monkeypatch.setattr(
        DummyWorld, "save_details", lambda self: pytest.fail("should not save")
    )
    w.run()


def test_failed_parquet_write_falls_back_to_csv(tmp_path, monkeypatch):
    original = world_module.save_table

    def no_parquet(data, path, **kwargs):
        if kwargs.get("storage_format") == "parquet" and Path(path).stem in TABLES:
            raise OSError("parquet is broken")
        return original(data, path, **kwargs)

    monkeypatch.setattr(world_module, "save_table", no_parquet)
    w = _world(tmp_path, "parquet", save_details_at_end=True)
    w.run()
    files = _files(tmp_path)
    assert {p.suffix for p in files.values()} == {".csv"}
    assert set(files) == set(TABLES)
    assert any("parquet is broken" in e for e in w.simulation_exceptions[N_STEPS])


def test_failed_final_write_never_raises(tmp_path, monkeypatch):
    original = world_module.save_table

    def broken(data, path, **kwargs):
        if Path(path).stem in TABLES:
            raise OSError("disk full")
        return original(data, path, **kwargs)

    w = _world(tmp_path, "parquet", save_details_at_end=True)
    monkeypatch.setattr(world_module, "save_table", broken)
    w.run()  # must not raise
    assert _files(tmp_path) == {}
    errors = w.simulation_exceptions[N_STEPS]
    assert len(errors) == 2 * len(TABLES)  # parquet then csv, for each table
    assert all("disk full" in e for e in errors)


def test_a_failing_table_does_not_stop_the_others(tmp_path, monkeypatch):
    original = world_module.save_table

    def no_negs(data, path, **kwargs):
        if Path(path).stem == "negs":
            raise OSError("negs broken")
        return original(data, path, **kwargs)

    monkeypatch.setattr(world_module, "save_table", no_negs)
    w = _world(tmp_path, save_details_at_end=True)
    w.run()
    assert set(_files(tmp_path)) == {"simsteps", "actions"}


def test_unpickled_old_world_without_new_attributes_works(tmp_path):
    w = _world(tmp_path)
    del w._save_details_at_end, w._simulation_ended
    w.run()
    assert set(_files(tmp_path)) == set(TABLES)


def test_nothing_is_written_without_a_log_folder():
    w = DummyWorld(n_steps=2, save_details_at_end=True)
    w.join(DummyAgent("A1"))
    w.join(DummyAgent("A2"))
    w.run()
    w.save_details()


@pytest.mark.parametrize(
    "value,expected", [("", False), ("0", False), ("1", True), ("true", True)]
)
def test_env_var_sets_the_default(value, expected):
    code = (
        "from negmas.tests.test_situated import DummyWorld;"
        "print(DummyWorld(n_steps=1)._save_details_at_end, "
        "DummyWorld(n_steps=1, save_details_at_end=False)._save_details_at_end)"
    )
    env = dict(os.environ, NEGMAS_SAVE_DETAILS_AT_END=value)
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert out.stdout.split() == [str(expected), "False"], out.stderr
