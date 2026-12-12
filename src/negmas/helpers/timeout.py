#!/usr/bin/env python
"""
Utilities for handling timeout and async calls
"""

from __future__ import annotations

import atexit
import ctypes
import math
import os
import threading
import time
import traceback
from concurrent.futures import TimeoutError
from concurrent.futures import thread as thread
from concurrent.futures.thread import ThreadPoolExecutor
from contextlib import contextmanager

from negmas import warnings

__all__ = [
    "TimeoutError",
    "TimeLimitExceeded",
    "TimeoutCaller",
    "force_single_thread",
    "single_thread",
]
SINGLE_THREAD_FORCED = False
_CHECK_TIME_LIMITS = False
_TIME_LIMIT_MARGIN = 1.0


class _NegmasTimeoutInterrupt(BaseException):
    """Injected into a worker thread when its call exceeds the timeout.

    Subclasses ``BaseException`` (not ``Exception``) so that ordinary
    ``except Exception`` handlers inside a negotiator do not accidentally
    swallow it and keep looping.
    """


class TimeLimitExceeded(TimeoutError):
    """A call run in single-thread mode with time-limit checks was stopped because
    it ran longer than ``margin`` times its time limit.

    It is a `TimeoutError`, so callers handle it like any timeout. ``where`` holds
    the traceback of the call at the moment it was stopped (where it was stuck).
    """

    def __init__(self, timeout: float, elapsed: float, where: str):
        self.timeout, self.elapsed, self.where = timeout, elapsed, where
        super().__init__(
            f"Call exceeded its time limit of {timeout:.4g}s and was stopped after "
            f"{elapsed:.4g}s at:\n{where}"
        )


def force_single_thread(
    on: bool = True, check_time_limits: bool = False, margin: float = 1.0
):
    """
    Forces negmas to use a single thread for all internal calls.

    Calls that would otherwise run in a worker thread to enforce a time limit (e.g.
    negotiator calls in `SAOMechanism` with a finite step or hidden time limit) run
    in the calling thread instead. This avoids a thread switch per call, which can be
    the dominant cost of a simulation (e.g. when training agents).

    Args:
        on: Use a single thread.
        check_time_limits: If False (default), time limits on calls are not enforced
            at all. If True, a call that ends after its time limit counts as timed out
            (as in multi-threaded mode) and a call still running after ``margin``
            times its time limit is interrupted and raises `TimeLimitExceeded` (a
            `TimeoutError`) telling where it was stuck. `SAOMechanism` treats it as
            a timeout and reports it in its exceptions (and so in the world's
            ``negotiator_exceptions``).
        margin: See ``check_time_limits`` (must be at least 1).

    Remarks:
        - The default can be set with the environment variable
          ``NEGMAS_SINGLE_THREAD``: ``1`` (single thread, no checks) or ``check``
          (single thread with time-limit checks). ``NEGMAS_TIME_LIMIT_MARGIN`` sets
          the margin.
        - Interrupting only works for pure-Python code: a call blocked in C code
          (``time.sleep``, numpy, I/O) is stopped only when that returns, and a call
          that catches ``BaseException`` around all its work in a loop cannot be
          stopped at all (in multi-threaded mode it would keep running in its
          thread while the caller moves on; here the caller waits for it).
        - Unlike multi-threaded mode, the caller waits for the call to end or be
          interrupted and any side effects of a late call have happened.
    """
    if margin < 1:
        raise ValueError(f"margin must be at least 1 (got {margin})")
    global SINGLE_THREAD_FORCED, _CHECK_TIME_LIMITS, _TIME_LIMIT_MARGIN
    SINGLE_THREAD_FORCED = on
    _CHECK_TIME_LIMITS = check_time_limits
    _TIME_LIMIT_MARGIN = margin


@contextmanager
def single_thread(check_time_limits: bool = False, margin: float = 1.0):
    """Context manager that temporarily forces single-threaded execution
    (see `force_single_thread`)."""
    old = SINGLE_THREAD_FORCED, _CHECK_TIME_LIMITS, _TIME_LIMIT_MARGIN
    force_single_thread(True, check_time_limits, margin)
    try:
        yield None
    finally:
        force_single_thread(*old)


def is_single_thread() -> bool:
    """Returns True if negmas is configured to use single-threaded execution."""
    return SINGLE_THREAD_FORCED


def _clear_async_exc(ident: int) -> None:
    """Clears an asynchronous exception still pending for the thread ``ident``."""
    try:
        ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_long(ident), None)
    except Exception:
        pass


class _Watchdog:
    """Interrupts calls run in the calling thread that overrun their deadline.

    A single daemon thread polls the armed calls; a call past its deadline is
    interrupted, again at every poll until it is disarmed (so a call that swallows
    the interrupt is still stopped).
    """

    POLL = 0.05

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.calls: dict[int, list] = {}
        self.thread: threading.Thread | None = None

    def arm(self, deadline: float) -> list:
        entry = [threading.get_ident(), deadline, False]
        with self.lock:
            self.calls[id(entry)] = entry
            if self.thread is None:
                self.thread = threading.Thread(
                    target=self._loop, name="negmas-time-limit-watchdog", daemon=True
                )
                self.thread.start()
        return entry

    def disarm(self, entry: list) -> bool:
        """Disarms; returns whether the call was interrupted (or was about to be)."""
        with self.lock:
            self.calls.pop(id(entry), None)
        if entry[2]:
            # an interrupt may still be pending for this thread
            _clear_async_exc(entry[0])
        return entry[2]

    def _loop(self) -> None:
        while True:
            time.sleep(self.POLL)
            now = time.perf_counter()
            with self.lock:
                for entry in self.calls.values():
                    if now > entry[1]:
                        entry[2] = True
                        TimeoutCaller._async_raise(entry[0], _NegmasTimeoutInterrupt)


_WATCHDOG = _Watchdog()


def _run_checked(to_run, timeout: float):
    """Runs ``to_run`` in this thread, enforcing ``timeout`` (see
    `force_single_thread`)."""
    start = time.perf_counter()
    entry = _WATCHDOG.arm(start + _TIME_LIMIT_MARGIN * max(timeout, 0.0))
    interrupt = None
    try:
        result = to_run()
    except _NegmasTimeoutInterrupt as e:
        interrupt = e
    finally:
        # the interrupt can arrive anywhere until the call is disarmed
        while True:
            try:
                fired = _WATCHDOG.disarm(entry)
                break
            except _NegmasTimeoutInterrupt:
                pass
    elapsed = time.perf_counter() - start
    if interrupt is not None:
        if not fired:
            raise interrupt  # meant for an enclosing call
        where = "".join(traceback.format_tb(interrupt.__traceback__)[1:])
        raise TimeLimitExceeded(timeout, elapsed, where) from None
    if fired:
        raise TimeLimitExceeded(
            timeout, elapsed, "(unknown: the call caught the interrupt and returned)"
        )
    if elapsed > timeout:
        raise TimeoutError()
    return result


class TimeoutCaller:
    """Executes callables with timeout support using a shared thread pool."""

    pool = None

    @classmethod
    def get_pool(cls):
        """Returns the shared thread pool, creating it if necessary."""
        if cls.pool is None:
            cls.pool = ThreadPoolExecutor()
        return cls.pool

    @staticmethod
    def _async_raise(ident: int, exc: type[BaseException]) -> None:
        """Best-effort: asynchronously raise ``exc`` in the thread ``ident``.

        Uses ``PyThreadState_SetAsyncExc`` so a worker thread stuck in a
        *pure-Python* loop unwinds instead of leaking and burning CPU forever.

        Remarks:
            - This only takes effect at a Python bytecode boundary. A thread
              blocked inside a C extension (numpy, an optimizer, ``time.sleep``,
              blocking I/O) will NOT be interrupted by this. The only robust way
              to stop such code is to run it in a separate process and kill the
              process (see the tournament ``external_timeout`` path).
        """
        try:
            res = ctypes.pythonapi.PyThreadState_SetAsyncExc(
                ctypes.c_long(ident), ctypes.py_object(exc)
            )
            if res > 1:
                # Should never affect more than one thread; undo if it did.
                ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_long(ident), None)
        except Exception:
            pass

    @classmethod
    def run(cls, to_run, timeout: float):
        """
        Executes a callable with a timeout limit.

        Args:
            to_run: A callable to execute in the thread pool.
            timeout: Maximum seconds to wait before raising TimeoutError.

        Remarks:
            - On timeout the worker thread is asked to stop by injecting an
              exception into it (best-effort, pure-Python loops only). This
              prevents the thread from leaking and burning CPU after the call
              is abandoned. CPU-bound C-extension code cannot be interrupted
              this way; use process isolation for a hard guarantee.
        """
        if is_single_thread():
            if _CHECK_TIME_LIMITS and timeout is not None and not math.isinf(timeout):
                return _run_checked(to_run, timeout)
            return to_run()
        pool = cls.get_pool()
        ident_holder: dict[str, int] = {}

        def _wrapped():
            ident_holder["ident"] = threading.get_ident()
            return to_run()

        future = pool.submit(_wrapped)  # type: ignore (Probably ok)
        try:
            result = future.result(timeout)
            return result
        except TimeoutError as s:
            future.cancel()
            # The abandoned worker thread keeps running; ask it to unwind so we
            # do not leak it (best-effort; see _async_raise remarks).
            ident = ident_holder.get("ident")
            if ident is not None and not future.done():
                cls._async_raise(ident, _NegmasTimeoutInterrupt)
            raise s

    @classmethod
    def cleanup(cls):
        """Shuts down the thread pool and cleans up any pending threads."""
        if cls.pool is not None:
            try:
                cls.pool.shutdown(wait=False)
                for t in cls.pool._threads:
                    # we are using an undocumented private value here. DANGEROUS
                    del thread._threads_queues[t]  # type: ignore
            except Exception:
                warnings.warn(
                    "NegMAS have finished processing but there may be some "
                    "threads still hanging there!! If your program does "
                    "not die by itself. Please press Ctrl-c to kill it",
                    warnings.NegmasShutdownWarning,
                )


def cleanup():
    """
    Used to cleanup at normal program exit
    """
    TimeoutCaller.cleanup()


TimeoutCaller.get_pool()
atexit.register(cleanup)

_mode = os.environ.get("NEGMAS_SINGLE_THREAD", "").strip().lower()
if _mode in ("1", "true", "yes", "on", "check"):
    force_single_thread(
        True,
        check_time_limits=_mode == "check",
        margin=float(os.environ.get("NEGMAS_TIME_LIMIT_MARGIN", "1")),
    )
