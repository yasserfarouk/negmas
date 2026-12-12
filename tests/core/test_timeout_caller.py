"""Semantics of `TimeoutCaller.run` (the thread hop used for per-call time limits).

Pins down results, exception propagation, which calls time out, what happens to a
timed-out call (it is interrupted when possible and the caller returns at the
deadline even if the call is blocked in C code) and that the pool stays usable.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
import threading
import time

import pytest

from negmas.helpers.timeout import TimeoutCaller, TimeoutError, _NegmasTimeoutInterrupt


class _Boom(Exception):
    pass


def test_timeout_caller_returns_value():
    assert TimeoutCaller.run(lambda: 42, 5) == 42
    assert TimeoutCaller.run(lambda: None, 5) is None


def test_timeout_caller_propagates_the_same_exception_object():
    err = _Boom("x", 1)

    def fn():
        raise err

    with pytest.raises(_Boom) as info:
        TimeoutCaller.run(fn, 5)
    assert info.value is err


def test_timeout_caller_pure_python_hang_times_out_and_unwinds():
    unwound = threading.Event()

    def spin():
        try:
            while True:
                pass
        except _NegmasTimeoutInterrupt:
            unwound.set()
            raise

    t0 = time.perf_counter()
    with pytest.raises(TimeoutError):
        TimeoutCaller.run(spin, 0.1)
    assert time.perf_counter() - t0 < 2.0
    assert unwound.wait(5.0), "the timed-out call was not interrupted"
    # the worker is usable again and gets no stray interrupt
    for i in range(20):
        assert TimeoutCaller.run(lambda i=i: i, 5) == i


def test_timeout_caller_blocking_c_call_returns_at_deadline():
    t0 = time.perf_counter()
    with pytest.raises(TimeoutError):
        TimeoutCaller.run(lambda: time.sleep(1.5), 0.1)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"caller waited {elapsed:.2f}s for a 0.1s timeout"
    assert TimeoutCaller.run(lambda: "after", 5) == "after"
    time.sleep(1.6)  # let the sleeping call end (and be absorbed)
    assert TimeoutCaller.run(lambda: "later", 5) == "later"


def test_timeout_caller_swallowed_interrupt_keeps_timeout():
    """A call that swallows the interrupt still times out for the caller.

    Where exactly the injected interrupt lands in the worker is up to the
    interpreter (Python 3.13 sometimes delivers it where neither the call's
    except nor its finally sees it), so only the caller-side contract is
    pinned: the caller times out and later calls still work.
    """

    def stubborn():
        end = time.perf_counter() + 0.5
        while time.perf_counter() < end:
            try:
                while time.perf_counter() < end:
                    pass
            except BaseException:  # noqa: BLE001 - negotiators do this
                pass
        return "late"

    start = time.perf_counter()
    with pytest.raises(TimeoutError):
        TimeoutCaller.run(stubborn, 0.05)
    assert time.perf_counter() - start < 0.45  # did not wait for the call
    assert TimeoutCaller.run(lambda: 7, 5) == 7


def test_timeout_caller_no_stray_interrupt_under_races():
    """Calls that finish right around their deadline never disturb later calls."""
    ok = timeouts = 0
    for i in range(400):
        d = 0.0005 * (i % 7)

        def near_deadline(d=d):
            end = time.perf_counter() + d
            while time.perf_counter() < end:
                pass
            return "done"

        try:
            assert TimeoutCaller.run(near_deadline, 0.0015) == "done"
            ok += 1
        except TimeoutError:
            timeouts += 1
        # an interrupt left pending for a reused worker would surface here
        assert TimeoutCaller.run(lambda i=i: i, 5) == i
    assert ok + timeouts == 400


def test_timeout_caller_nested_calls():
    def outer():
        return str(TimeoutCaller.run(lambda: "inner", 5)) + "+outer"

    assert TimeoutCaller.run(outer, 5) == "inner+outer"

    def outer_inner_times_out():
        try:
            TimeoutCaller.run(lambda: time.sleep(0.5), 0.05)
        except TimeoutError:
            return "inner timed out"
        return "no"

    assert TimeoutCaller.run(outer_inner_times_out, 5) == "inner timed out"


def test_timeout_caller_concurrent_callers():
    results: dict[int, object] = {}

    def caller(k):
        results[k] = [TimeoutCaller.run(lambda j=j: (k, j), 5) for j in range(50)]

    threads = [threading.Thread(target=caller, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == {k: [(k, j) for j in range(50)] for k in range(8)}


def _run_script(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_timeout_caller_after_cleanup_raises():
    r = _run_script(
        """
        from negmas.helpers.timeout import TimeoutCaller, cleanup
        assert TimeoutCaller.run(lambda: 1, 5) == 1
        cleanup()
        try:
            TimeoutCaller.run(lambda: 1, 5)
        except RuntimeError as e:
            print("RAISED", e)
        """
    )
    assert "RAISED cannot schedule new futures after shutdown" in r.stdout, r.stderr
