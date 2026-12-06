"""Adaptive utility function inverter that automatically selects the best available
inverter for the given ufun.

``AdaptiveInverseUtilityFunction`` inspects the wrapped ufun's type and outcome-space
size at ``init()`` time and delegates all queries to the most appropriate concrete
inverter:

* Small/medium discrete outcome spaces (cardinality ≤ ``max_presorting_outcomes``) →
  `PresortingInverseUtilityFunction` (exact enumeration + sorting, always preferred
  when the space is small enough to enumerate).
* Large or continuous ``LinearAdditiveUtilityFunction`` /``LinearUtilityFunction``
  outcome spaces (cardinality > ``max_presorting_outcomes``) →
  `BIDSInverseUtilityFunction` (approximate, but scalable to very large spaces
  via dynamic programming). Continuous/uncountable issues are discretized
  internally (see `BIDSInverseUtilityFunction`), so this applies to hybrid and
  fully-continuous outcome spaces too.
* Any other ufun type on a small/medium space → `PresortingInverseUtilityFunction`;
  on a finite space larger than ``max_presorting_outcomes`` →
  `SearchInverseUtilityFunction`, which never enumerates (BIDS only works with
  additive ufuns, and presorting would enumerate the whole discrete space
  whatever its ``max_cache_size``).

This class is the recommended entry point when you do not want to couple your code
to a specific inverter implementation.
"""

from __future__ import annotations

from typing import Any

from negmas.outcomes import DEFAULT_LEVELS, Outcome

from ..protocols import InverseUFun
from .bids import BIDSInverseUtilityFunction
from .presorting import PresortingInverseUtilityFunction

__all__ = ["AdaptiveInverseUtilityFunction"]

# Default cardinality threshold above which BIDS is preferred over Presorting
# for linear-additive ufuns.  1,000,000 outcomes can be sorted in ~1-2 seconds;
# above that, the O(n log n) init cost of Presorting starts to dominate.
_DEFAULT_MAX_PRESORTING = 1_000_000


class AdaptiveInverseUtilityFunction(InverseUFun):
    """Automatically selects the best ``InverseUFun`` implementation.

    At ``init()`` time the outcome-space cardinality is checked and the best
    concrete inverter is chosen:

    * **Small/medium spaces** (cardinality ≤ ``max_presorting_outcomes``) →
      `PresortingInverseUtilityFunction`: exact enumeration + sort.  Preferred
      whenever feasible because BIDS is inherently approximate.
    * **Large additive spaces** (``LinearAdditiveUtilityFunction`` or
      ``LinearUtilityFunction`` with cardinality > ``max_presorting_outcomes``) →
      `BIDSInverseUtilityFunction`: approximate dynamic programming, scalable to
      hundreds of issues / 10^250 outcomes. Continuous issues are discretized
      internally, so this includes continuous and hybrid outcome spaces.
    * **Large non-additive spaces** (finite, cardinality >
      ``max_presorting_outcomes``) → `SearchInverseUtilityFunction`: presorting
      over a searched pool of outcomes; never enumerates.

    All ``InverseUFun`` method calls are forwarded to the selected delegate.
    The fallback/tolerance behavior is inherited from the delegate (which is
    always a clamping inverter — see module docs).

    Args:
        ufun: The utility function to invert.
        max_presorting_outcomes: Outcome-space cardinality threshold below which
            `PresortingInverseUtilityFunction` is always used (even for additive
            ufuns), because it is exact.  Default: 1,000,000.
        bids_precision: ``precision`` argument forwarded to
            `BIDSInverseUtilityFunction` when BIDS is selected (default: 3).
        bids_n_samples: ``n_samples`` argument forwarded to
            `BIDSInverseUtilityFunction` (default: 50).
        bids_continuous_levels: ``continuous_levels`` argument forwarded to
            `BIDSInverseUtilityFunction`, controlling how finely any
            non-discrete issue is discretized. Defaults to
            `negmas.outcomes.DEFAULT_LEVELS`.
        **presorting_kwargs: Keyword arguments forwarded to
            `PresortingInverseUtilityFunction` when presorting is selected
            (e.g. ``rational_only``, ``levels``, ``max_cache_size``).
    """

    def __init__(
        self,
        ufun: Any,
        max_presorting_outcomes: int = _DEFAULT_MAX_PRESORTING,
        bids_precision: int = 3,
        bids_n_samples: int = 50,
        bids_continuous_levels: int = DEFAULT_LEVELS,
        **presorting_kwargs: Any,
    ) -> None:
        self._ufun = ufun
        self._max_presorting = max_presorting_outcomes
        self._bids_precision = bids_precision
        self._bids_n_samples = bids_n_samples
        self._bids_continuous_levels = bids_continuous_levels
        self._presorting_kwargs = presorting_kwargs
        self._delegate: InverseUFun | None = None
        self._initialized = False

    # ------------------------------------------------------------------
    # Protocol properties
    # ------------------------------------------------------------------

    @property
    def ufun(self) -> Any:
        return self._ufun

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def delegate(self) -> InverseUFun | None:
        """The concrete inverter currently in use (set after ``init()``)."""
        return self._delegate

    # ------------------------------------------------------------------
    # init
    # ------------------------------------------------------------------

    def _select_delegate(self) -> InverseUFun:
        """Chooses (without initializing) the best concrete inverter for *ufun*."""
        from ..crisp.linear import LinearAdditiveUtilityFunction
        from .search import (
            SearchInverseUtilityFunction,
            needs_search,
            too_large_to_enumerate,
        )

        if needs_search(self._ufun.outcome_space):
            # list (or other non-enumerable) issues: search, never enumerate
            kw = {
                k: v
                for k, v in self._presorting_kwargs.items()
                if k in ("rational_only", "eps", "rel_eps", "clamp_tolerance")
            }
            return SearchInverseUtilityFunction(self._ufun, **kw)

        # Unwrap wrappers to inspect the base ufun type
        base = self._ufun
        while hasattr(base, "ufun") and not isinstance(
            base, LinearAdditiveUtilityFunction
        ):
            base = base.ufun  # type: ignore[attr-defined]

        is_additive = isinstance(base, LinearAdditiveUtilityFunction) and bool(
            getattr(base, "issues", None)
        )

        # Check outcome-space cardinality to decide whether Presorting is feasible
        use_bids = False
        if is_additive:
            os = self._ufun.outcome_space
            cardinality = os.cardinality if os is not None else float("inf")
            use_bids = cardinality > self._max_presorting and not getattr(
                os, "constraints", None
            )  # BIDS ignores outcome-space constraints

        if use_bids:
            return BIDSInverseUtilityFunction(
                self._ufun,
                precision=self._bids_precision,
                n_samples=self._bids_n_samples,
                continuous_levels=self._bids_continuous_levels,
            )
        if too_large_to_enumerate(self._ufun.outcome_space, self._max_presorting):
            # Presorting would enumerate the whole discrete space (its
            # ``max_cache_size`` cannot shrink an already-discrete space).
            kw = {
                k: v
                for k, v in self._presorting_kwargs.items()
                if k in ("rational_only", "eps", "rel_eps", "clamp_tolerance")
            }
            return SearchInverseUtilityFunction(self._ufun, **kw)
        return PresortingInverseUtilityFunction(self._ufun, **self._presorting_kwargs)

    def init(self) -> None:
        """Select and initialise the best concrete inverter for *ufun*.

        The delegate consults the ufun's saved inverse in its own ``init()``, so
        a cached inverse is picked up here too.
        """
        self._delegate = self._select_delegate()
        self._delegate.init()
        self._initialized = True

    # ------------------------------------------------------------------
    # Persistence (forwarded to the selected delegate)
    # ------------------------------------------------------------------

    def persistable_config(self) -> dict[str, Any] | None:
        """The delegate's array-affecting configuration, or ``None`` if not persistable.

        Selects the delegate (without the expensive ``init()``) so the effective
        configuration can be computed before any work is done.
        """
        delegate = self._delegate or self._select_delegate()
        getter = getattr(delegate, "persistable_config", None)
        return getter() if getter is not None else None

    def persist_state(self) -> dict[str, Any] | None:
        """Forwards to the delegate, or ``None`` if it cannot be persisted."""
        delegate = self._delegate
        if delegate is None or not hasattr(delegate, "persist_state"):
            return None
        return delegate.persist_state()  # type: ignore[attr-defined]

    def restore_state(self, state: dict[str, Any]) -> bool:
        """Restores a cached inverse into a freshly selected delegate.

        Returns False when the delegate this ufun/outcome-space would select is
        not one that supports persistence (e.g. BIDS for a very large additive
        space), so the caller rebuilds normally.
        """
        delegate = self._select_delegate()
        if not hasattr(delegate, "restore_state"):
            return False
        if not delegate.restore_state(state):  # type: ignore[attr-defined]
            return False
        self._delegate = delegate
        self._initialized = True
        return True

    # ------------------------------------------------------------------
    # Delegation helpers
    # ------------------------------------------------------------------

    def _d(self) -> InverseUFun:
        if self._delegate is None:
            raise RuntimeError(
                "AdaptiveInverseUtilityFunction.init() has not been called."
            )
        return self._delegate

    # ------------------------------------------------------------------
    # InverseUFun protocol
    # ------------------------------------------------------------------

    def some(
        self, rng: float | tuple[float, float], normalized: bool, n: int | None = None
    ) -> list[Outcome]:
        return self._d().some(rng, normalized, n)

    def one_in(
        self,
        rng: float | tuple[float, float],
        normalized: bool,
        fallback_to_higher: bool = True,
        fallback_to_best: bool = True,
    ) -> Outcome | None:
        return self._d().one_in(rng, normalized, fallback_to_higher, fallback_to_best)

    def closest(self, target: float, normalized: bool = False) -> Outcome | None:
        return self._d().closest(target, normalized)

    def best_in(
        self, rng: float | tuple[float, float], normalized: bool
    ) -> Outcome | None:
        return self._d().best_in(rng, normalized)

    def worst_in(
        self, rng: float | tuple[float, float], normalized: bool
    ) -> Outcome | None:
        return self._d().worst_in(rng, normalized)

    def within_fractions(self, rng: tuple[float, float]) -> list[Outcome]:
        return self._d().within_fractions(rng)

    def within_indices(self, rng: tuple[int, int]) -> list[Outcome]:
        return self._d().within_indices(rng)

    def min(self) -> float:
        return self._d().min()

    def max(self) -> float:
        return self._d().max()

    def worst(self) -> Outcome | None:
        return self._d().worst()

    def best(self) -> Outcome | None:
        return self._d().best()

    def minmax(self) -> tuple[float, float]:
        return self._d().minmax()

    def extreme_outcomes(self) -> tuple[Outcome | None, Outcome | None]:
        return self._d().extreme_outcomes()

    def next_worse(self) -> Outcome | None:
        delegate = self._d()
        if hasattr(delegate, "next_worse"):
            return delegate.next_worse()
        return None

    def next_better(self) -> Outcome | None:
        delegate = self._d()
        if hasattr(delegate, "next_better"):
            return delegate.next_better()
        return None

    def outcome_at(self, indx: int) -> Outcome | None:
        """Returns the outcome at rank *indx* (0 = best) when supported.

        If the selected delegate does not provide an ``outcome_at`` method
        (e.g. BIDS), this falls back to ``within_indices((indx, indx))``.
        """
        if indx < 0:
            return None
        delegate = self._d()
        if hasattr(delegate, "outcome_at"):
            return delegate.outcome_at(indx)  # type: ignore[no-any-return]
        outcomes = delegate.within_indices((indx, indx))
        if outcomes:
            return outcomes[0]
        if indx == 0:
            return delegate.best()
        return None

    def utility_at(self, indx: int) -> float | None:
        """Returns utility at rank *indx* when supported."""
        delegate = self._d()
        if hasattr(delegate, "utility_at"):
            return delegate.utility_at(indx)  # type: ignore[no-any-return]
        outcome = self.outcome_at(indx)
        return float(self._ufun(outcome)) if outcome is not None else None

    @property
    def outcomes(self) -> list[Outcome]:
        """Returns delegate outcomes when available, otherwise an empty list."""
        delegate = self._d()
        if hasattr(delegate, "outcomes"):
            return delegate.outcomes  # type: ignore[no-any-return]
        return []

    def __call__(
        self, rng: float | tuple[float, float], normalized: bool
    ) -> Outcome | None:
        """Calling an inverse ufun directly is equivalent to calling ``one_in()``."""
        return self._d().one_in(rng, normalized)
