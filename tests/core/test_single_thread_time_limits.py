"""Single-thread mode (no thread hop per call) with optional time-limit checks."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import pytest

from negmas.helpers import timeout as T
from negmas.helpers.timeout import (
    TimeLimitExceeded,
    TimeoutCaller,
    TimeoutError,
    force_single_thread,
    is_single_thread,
    single_thread,
)
from negmas.outcomes import make_issue
from negmas.preferences import LinearAdditiveUtilityFunction as U
from negmas.sao.mechanism import SAOMechanism
from negmas.sao.negotiators import AspirationNegotiator


def _spin_forever():
    x = 0
    while True:
        x += 1


def _busy(seconds):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass
    return "done"


def test_single_thread_is_off_by_default_and_context_restores():
    assert not is_single_thread()
    with single_thread(check_time_limits=True, margin=2):
        assert is_single_thread() and T._CHECK_TIME_LIMITS
        assert T._TIME_LIMIT_MARGIN == 2
        with single_thread():
            assert not T._CHECK_TIME_LIMITS
        assert T._CHECK_TIME_LIMITS
    assert not is_single_thread() and not T._CHECK_TIME_LIMITS


def test_single_thread_without_checks_keeps_old_behaviour():
    with single_thread():
        # runs in the caller's thread and is never timed out
        assert TimeoutCaller.run(lambda: _busy(0.2), 0.01) == "done"


def test_checked_fast_call_and_exceptions():
    with single_thread(check_time_limits=True):
        assert TimeoutCaller.run(lambda: 5, 5) == 5
        with pytest.raises(ValueError, match="bad"):
            TimeoutCaller.run(lambda: (_ for _ in ()).throw(ValueError("bad")), 5)


def test_checked_late_call_times_out_like_threaded_mode():
    with single_thread(check_time_limits=True, margin=100):
        with pytest.raises(TimeoutError) as info:
            TimeoutCaller.run(lambda: _busy(0.2), 0.05)
        assert not isinstance(info.value, TimeLimitExceeded)


def test_checked_stuck_call_is_stopped_and_located():
    with single_thread(check_time_limits=True):
        t0 = time.perf_counter()
        with pytest.raises(TimeLimitExceeded) as info:
            TimeoutCaller.run(_spin_forever, 0.1)
        assert time.perf_counter() - t0 < 10.0  # loose: loaded machines
        assert "_spin_forever" in info.value.where
        assert "_spin_forever" in str(info.value)
        # no interrupt leaks into later calls
        for i in range(50):
            assert TimeoutCaller.run(lambda i=i: i, 5) == i


def test_checked_call_catching_exception_is_still_stopped():
    def careless():
        while True:
            try:
                _busy(0.01)
            except Exception:  # noqa: BLE001 - does not catch the interrupt
                pass

    with single_thread(check_time_limits=True):
        with pytest.raises(TimeLimitExceeded) as info:
            TimeoutCaller.run(careless, 0.1)
        assert "careless" in info.value.where
        assert TimeoutCaller.run(lambda: "ok", 5) == "ok"


def test_checked_call_that_swallows_the_interrupt_once_is_reported():
    def swallow_once():
        try:
            _spin_forever()
        except BaseException:  # noqa: BLE001
            pass
        return "late"

    with single_thread(check_time_limits=True):
        with pytest.raises(TimeLimitExceeded) as info:
            TimeoutCaller.run(swallow_once, 0.1)
        assert "caught the interrupt" in info.value.where
        assert TimeoutCaller.run(lambda: "ok", 5) == "ok"


def test_checked_margin_delays_the_interrupt():
    with single_thread(check_time_limits=True, margin=5):
        t0 = time.perf_counter()
        with pytest.raises(TimeLimitExceeded):
            TimeoutCaller.run(_spin_forever, 0.1)
        assert time.perf_counter() - t0 >= 0.5


def test_checked_nested_calls():
    def outer():
        try:
            TimeoutCaller.run(_spin_forever, 0.1)
        except TimeLimitExceeded:
            return "inner stopped"

    with single_thread(check_time_limits=True):
        assert TimeoutCaller.run(outer, 10) == "inner stopped"
        # the outer deadline stops an inner call with a longer limit
        with pytest.raises(TimeLimitExceeded):
            TimeoutCaller.run(lambda: TimeoutCaller.run(_spin_forever, 100), 0.1)


def test_checked_no_stray_interrupts_near_deadlines():
    with single_thread(check_time_limits=True):
        for i in range(200):
            try:
                TimeoutCaller.run(lambda: _busy(0.0005 * (i % 5)), 0.05 + 0.001)
            except TimeoutError:
                pass
            assert TimeoutCaller.run(lambda i=i: i, 5) == i


def test_margin_must_be_at_least_one():
    with pytest.raises(ValueError):
        force_single_thread(True, check_time_limits=True, margin=0.5)
    assert not is_single_thread()


class _StuckAtStep2(AspirationNegotiator):
    def __call__(self, state, dest=None):  # type: ignore[override]
        if state.step >= 2:
            _spin_forever()
        return super().__call__(state, dest)


def _stuck_negotiation():
    issues = [make_issue(10, "a")]
    m = SAOMechanism(issues=issues, n_steps=50, step_time_limit=0.2)
    stuck = _StuckAtStep2(name="stuck")
    m.add(stuck, preferences=U.random(issues=issues, reserved_value=0.99))
    m.add(
        AspirationNegotiator(), preferences=U.random(issues=issues, reserved_value=0.99)
    )
    return m, stuck


def test_sao_reports_a_stuck_negotiator_in_checked_single_thread_mode():
    m, stuck = _stuck_negotiation()
    with single_thread(check_time_limits=True):
        m.run()
    assert m.state.timedout and m.state.agreement is None
    reports = m.stats["exceptions"][stuck.id]
    assert len(reports) == 1
    assert "exceeded its time limit" in reports[0]
    assert "_spin_forever" in reports[0]  # where it was stuck


def test_sao_threaded_mode_times_out_the_same_way_without_report():
    m, stuck = _stuck_negotiation()
    m.run()
    assert m.state.timedout and m.state.agreement is None
    assert not m.stats["exceptions"].get(stuck.id)


def test_env_var_switches_single_thread_mode():
    code = (
        "from negmas.helpers import timeout as T;"
        "print(T.is_single_thread(), T._CHECK_TIME_LIMITS, T._TIME_LIMIT_MARGIN)"
    )
    for value, expected in (
        ("", "False False 1.0"),
        ("0", "False False 1.0"),
        ("1", "True False 3.0"),
        ("check", "True True 3.0"),
    ):
        env = dict(os.environ, NEGMAS_SINGLE_THREAD=value, NEGMAS_TIME_LIMIT_MARGIN="3")
        out = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True
        )
        assert out.stdout.strip() == expected, (value, out.stderr)
