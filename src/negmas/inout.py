"""
Defines import/export functionality
"""

from __future__ import annotations
from copy import deepcopy
import math
from os import PathLike, listdir
from pathlib import Path
from random import shuffle
from typing import Any, Callable, Iterable, Sequence
import xml.etree.ElementTree as ET

from negmas.plots.util import DEFAULT_IMAGE_FORMAT
from attrs import define, field, evolve

from negmas.helpers.inout import dump, load
from negmas.helpers.strings import unique_name
from negmas.helpers.types import get_full_type_name
from negmas.outcomes.outcome_space import make_os
from negmas.preferences.crisp.linear import LinearAdditiveUtilityFunction
from negmas.preferences.ops import (
    ScenarioStats,
    SessionMetrics,
    NegotiatorMetrics,
    FullMetrics,
    calc_negotiator_metrics,
    calc_full_metrics,
    calc_scenario_stats,
    calc_session_metrics,
    calc_standard_info,
    correct_reserved_value,
    estimate_max_dist,
    kalai_point_convex_hull,
    ks_point_convex_hull,
    max_welfare_points_convex_hull,
    nash_point_convex_hull,
    pareto_frontier_convex_hull,
)
from negmas.sao.mechanism import SAOMechanism
from negmas.serialization import (
    PYTHON_CLASS_IDENTIFIER,
    SCENARIO_TYPE_MODULES,
    deserialize,
    restrict_types,
    serialize,
)
from negmas.helpers.types import safe_mode_from_env

from .mechanisms import Mechanism
from .negotiators import Negotiator
from .outcomes import (
    CartesianOutcomeSpace,
    Issue,
    Outcome,
    OutcomeSpace,
    issues_from_genius,
    issues_from_geniusweb,
)
from .preferences import (
    BaseUtilityFunction,
    DiscountedUtilityFunction,
    UtilityFunction,
    conflict_level,
    kalai_points,
    ks_points,
    make_discounted_ufun,
    max_welfare_points,
    nash_points,
    opposition_level,
    pareto_frontier,
    winwin_level,
    Stability,
    STATIONARY,
)
from .preferences.value_fun import TableFun

__all__ = [
    "Scenario",
    "scenario_size",
    "load_genius_domain",
    "load_genius_domain_from_folder",
    "find_genius_domain_and_utility_files",
    "load_geniusweb_domain",
    "load_geniusweb_domain_from_folder",
    "find_geniusweb_domain_and_utility_files",
    "get_domain_issues",
]

STATS_MAX_CARDINALITY = 10_000_000_000
GENIUSWEB_UFUN_TYPES = ("LinearAdditiveUtilitySpace",)
INFO_FILE_NAME = "_info"
STATS_FILE_NAME = "_stats.yaml"


def scenario_size(self: Scenario):
    """Computes the scenario complexity as outcome space size times time steps.

    Args:
        self: The scenario to measure

    Returns:
        The estimated scenario size/complexity
    """
    size = self.outcome_space.cardinality
    if math.isinf(size):
        size = self.outcome_space.cardinality_if_discretized(10)
    for key in ("n_steps", "time_limit", "hiddent_time_limit"):
        n = self.mechanism_params.get(key, float("inf"))
        if n is not None and not math.isinf(n):
            size = size * n
    return size


def _short_negmas_type_name(full_name: str) -> str:
    """The bare class name when ``negmas.<name>`` is that class, else ``full_name``.

    Saved scenarios use bare names for classes the ``negmas`` package exports;
    any other negmas class keeps its full name so it can be loaded back.
    """
    import negmas

    short = full_name.split(".")[-1]
    try:
        obj = getattr(negmas, short)
    except AttributeError:
        return full_name
    if f"{getattr(obj, '__module__', '')}.{getattr(obj, '__name__', '')}" == full_name:
        return short
    return full_name


@define
class Scenario:
    """
    A class representing a negotiation domain
    """

    outcome_space: CartesianOutcomeSpace
    ufuns: tuple[UtilityFunction, ...]
    mechanism_type: type[Mechanism] | None = SAOMechanism
    mechanism_params: dict = field(factory=dict)
    info: dict[str, Any] = field(factory=dict)
    stats: ScenarioStats | None = None
    name: str | None = field(default=None)
    source: Path | tuple[Path, ...] | None = field(default=None)

    def __attrs_post_init__(self):
        """Infer name from outcome_space if not explicitly provided."""
        if self.name is None:
            object.__setattr__(
                self,
                "name",
                self.outcome_space.name if self.outcome_space.name else None,
            )

    def __lt__(self, other: Scenario):
        """Compares scenarios by their size/complexity for sorting."""
        return scenario_size(self) < scenario_size(other)

    @property
    def issues(self) -> tuple[Issue, ...]:
        """The negotiation issues defining the outcome space."""
        return self.outcome_space.issues

    @property
    def is_linear(self) -> bool:
        """Checks if all utility functions in the scenario are linear.

        Returns:
            True if all utility functions are linear (including LinearAdditiveUtilityFunction,
            AffineUtilityFunction, LinearUtilityFunction, LinearUtilityAggregationFunction,
            or ConstUtilityFunction). Handles DiscountedUtilityFunction by checking the
            base utility function.

        Examples:
            >>> from negmas import make_issue, Scenario
            >>> from negmas.preferences import LinearUtilityFunction
            >>> issues = [make_issue([0, 1, 2], "x")]
            >>> u1 = LinearUtilityFunction(weights=[1.0], issues=issues)
            >>> u2 = LinearUtilityFunction(weights=[0.5], issues=issues)
            >>> scenario = Scenario(outcome_space=make_os(issues), ufuns=(u1, u2))
            >>> scenario.is_linear
            True
        """
        from negmas.preferences.crisp.const import ConstUtilityFunction
        from negmas.preferences.crisp.linear import (
            AffineUtilityFunction,
            LinearAdditiveUtilityFunction,
            LinearUtilityAggregationFunction,
            LinearUtilityFunction,
        )
        from negmas.preferences.discounted import DiscountedUtilityFunction

        def is_linear_ufun(ufun: BaseUtilityFunction) -> bool:
            """Recursively check if a ufun (possibly discounted) is linear."""
            if isinstance(ufun, DiscountedUtilityFunction):
                return is_linear_ufun(ufun.ufun)
            return isinstance(
                ufun,
                (
                    LinearAdditiveUtilityFunction,
                    AffineUtilityFunction,
                    LinearUtilityAggregationFunction,
                    LinearUtilityFunction,
                    ConstUtilityFunction,
                ),
            )

        return all(is_linear_ufun(u) for u in self.ufuns)

    @property
    def stability(self) -> Stability:
        """Returns the combined stability of all utility functions in the scenario.

        The combined stability is the bitwise AND of all ufun stabilities, meaning
        a flag is only set if ALL ufuns have that flag set.

        Returns:
            Stability flags that are common to all ufuns in the scenario.

        Examples:
            >>> from negmas import make_issue, Scenario
            >>> from negmas.preferences import LinearUtilityFunction, STATIONARY
            >>> issues = [make_issue([0, 1, 2], "x")]
            >>> u1 = LinearUtilityFunction(weights=[1.0], issues=issues)
            >>> u2 = LinearUtilityFunction(weights=[0.5], issues=issues)
            >>> scenario = Scenario(outcome_space=make_os(issues), ufuns=(u1, u2))
            >>> scenario.stability == STATIONARY
            True
        """
        if not self.ufuns:
            return STATIONARY
        result = self.ufuns[0].stability
        for ufun in self.ufuns[1:]:
            result = Stability(int(result) & int(ufun.stability))
        return result

    def is_volatile(self) -> bool:
        """Check if the scenario is volatile (any ufun has no stability guarantees).

        Returns True if the combined stability is VOLATILE (value = 0).
        """
        return self.stability.is_volatile

    def is_stationary(self) -> bool:
        """Check if all ufuns in the scenario are fully stationary.

        Returns True only if ALL ufuns have ALL stability flags set.
        """
        return self.stability.is_stationary

    def is_session_dependent(self) -> bool:
        """Check if any ufun depends on session details (NMI)."""
        return self.stability.is_session_dependent

    def is_state_dependent(self) -> bool:
        """Check if any ufun depends on state variables."""
        return self.stability.is_state_dependent

    @property
    def has_stable_min(self) -> bool:
        """Check if minimum utility is stable for all ufuns."""
        return self.stability.has_stable_min

    @property
    def has_stable_max(self) -> bool:
        """Check if maximum utility is stable for all ufuns."""
        return self.stability.has_stable_max

    @property
    def has_stable_ordering(self) -> bool:
        """Check if outcome ordering is stable for all ufuns."""
        return self.stability.has_stable_ordering

    @property
    def has_stable_diff_ratios(self) -> bool:
        """Check if relative utility differences are stable for all ufuns."""
        return self.stability.has_stable_diff_ratios

    def plot(
        self,
        ufun_indices: tuple[int, int] | None = None,
        backend: str = "matplotlib",
        convex_hull: bool = False,
        **kwargs,
    ):
        """Visualizes the scenario's utility space using a 2D plot.

        Args:
            ufun_indices: Tuple of (i, j) specifying which pair of utility functions to plot.
                If None, plots the first two ufuns (indices 0 and 1).
                For scenarios with exactly 2 ufuns, this parameter is ignored.
            backend: Plotting backend to use. Either "matplotlib" or "plotly". Default is "matplotlib".
            convex_hull: If True, plot the ``P∞`` (convex-hull) Pareto frontier
                and mixture bargaining solutions; otherwise the ordinary
                single-negotiation ``P`` frontier and discrete solutions
                (default).
            **kwargs: Additional arguments passed to plot_2dutils.

        Returns:
            A matplotlib Figure object if backend="matplotlib", or a plotly Figure object if backend="plotly".

        Raises:
            ValueError: If the scenario has fewer than 2 utility functions, or if backend is invalid.
            IndexError: If ufun_indices contains invalid indices.
        """
        from negmas.plots.util import plot_2dutils

        if backend not in ("matplotlib", "plotly"):
            raise ValueError(
                f"Invalid backend '{backend}'. Must be 'matplotlib' or 'plotly'."
            )

        if len(self.ufuns) < 2:
            raise ValueError(
                f"Cannot plot scenario with {len(self.ufuns)} utility function(s). Need at least 2."
            )

        # Determine which pair to plot
        if ufun_indices is None:
            i, j = 0, 1
        else:
            i, j = ufun_indices
            if i < 0 or i >= len(self.ufuns) or j < 0 or j >= len(self.ufuns):
                raise IndexError(
                    f"Invalid ufun_indices ({i}, {j}). Must be in range [0, {len(self.ufuns) - 1}]."
                )
            if i == j:
                raise ValueError(
                    f"Cannot plot the same utility function twice: ufun_indices=({i}, {j})."
                )

        plotting_ufuns = (self.ufuns[i], self.ufuns[j])
        plotting_names = (self.ufuns[i].name, self.ufuns[j].name)

        return plot_2dutils(
            [],
            plotting_ufuns,
            plotting_names,
            offering_negotiators=plotting_names,
            issues=self.outcome_space.issues,
            backend=backend,
            convex_hull=convex_hull,
            **kwargs,
        )

    def save_plots(
        self,
        folder: Path | str,
        ext: str = DEFAULT_IMAGE_FORMAT,
        backend: str = "matplotlib",
        convex_hull: bool = False,
        **plot_kwargs,
    ) -> list[Path]:
        """Saves utility space plots for all pairs of utility functions.

        Args:
            folder: Destination folder where plots will be saved.
            ext: Image file extension (e.g., 'png', 'jpg', 'svg', 'pdf', 'webp').
                Defaults to DEFAULT_IMAGE_FORMAT from negmas.plots.util (currently 'webp').
            backend: Plotting backend to use. Either "matplotlib" or "plotly". Default is "matplotlib".
            convex_hull: If True, plot under the ``P∞`` (convex-hull) evaluation
                model; otherwise the ordinary ``P`` model (default). Forwarded
                to `plot`.
            **plot_kwargs: Additional arguments passed to plot() method.

        Returns:
            List of Path objects for all saved plot files.

        Raises:
            ValueError: If the scenario has fewer than 2 utility functions, or if backend is invalid.

        Remarks:
            - For scenarios with exactly 2 ufuns: saves a single plot as "_plot.{ext}"
            - For scenarios with >2 ufuns: creates a "_plots/" subfolder and saves plots with names:
              "{u0_name}-{u1_name}.{ext}", "{u1_name}-{u2_name}.{ext}", ..., "{u{n-1}_name}-{u0_name}.{ext}"
              This creates a circular sequence of plots for all consecutive pairs plus the wraparound.
            - For matplotlib backend, uses Figure.savefig() to save plots.
            - For plotly backend, uses Figure.write_image() to save plots.
        """

        if backend not in ("matplotlib", "plotly"):
            raise ValueError(
                f"Invalid backend '{backend}'. Must be 'matplotlib' or 'plotly'."
            )

        if len(self.ufuns) < 2:
            raise ValueError(
                f"Cannot save plots for scenario with {len(self.ufuns)} utility function(s). Need at least 2."
            )

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)

        # Ensure extension starts with a dot
        if not ext.startswith("."):
            ext = f".{ext}"

        saved_files = []

        if len(self.ufuns) == 2:
            # Single plot: save as _plot.{ext}
            plot_path = folder / f"_plot{ext}"
            fig = self.plot(
                ufun_indices=(0, 1),
                backend=backend,
                convex_hull=convex_hull,
                **plot_kwargs,
            )
            if backend == "matplotlib":
                fig.savefig(str(plot_path), bbox_inches="tight")  # type: ignore
            else:  # plotly
                from negmas.plots._browser import write_image as _write_image

                _write_image(fig, plot_path)
            saved_files.append(plot_path)
        else:
            # Multiple plots: create _plots/ subfolder
            plots_folder = folder / "_plots"
            plots_folder.mkdir(parents=True, exist_ok=True)

            # Generate circular pairs: (0,1), (1,2), (2,3), ..., (n-1,0)
            n = len(self.ufuns)
            for i in range(n):
                j = (i + 1) % n
                u_i_name = self.ufuns[i].name or f"u{i}"
                u_j_name = self.ufuns[j].name or f"u{j}"

                # Clean names to be filesystem-safe
                u_i_name = u_i_name.replace("/", "-").replace("\\", "-")
                u_j_name = u_j_name.replace("/", "-").replace("\\", "-")

                plot_path = plots_folder / f"{u_i_name}-{u_j_name}{ext}"
                fig = self.plot(
                    ufun_indices=(i, j),
                    backend=backend,
                    convex_hull=convex_hull,
                    **plot_kwargs,
                )
                if backend == "matplotlib":
                    fig.savefig(str(plot_path), bbox_inches="tight")  # type: ignore
                else:  # plotly
                    from negmas.plots._browser import write_image as _write_image

                    _write_image(fig, plot_path)
                saved_files.append(plot_path)

        return saved_files

    def to_genius_files(self, domain_path: Path, ufun_paths: list[Path]):
        """
        Save domain and ufun files to the `path` as XML.
        """
        from negmas.preferences.discounted import DiscountedUtilityFunction

        domain_path = Path(domain_path)
        ufun_paths = [Path(_) for _ in ufun_paths]
        if len(self.ufuns) != len(ufun_paths):
            raise ValueError(
                f"I have {len(self.ufuns)} ufuns but {len(ufun_paths)} paths were passed!!"
            )
        domain_path.parent.mkdir(parents=True, exist_ok=True)
        self.outcome_space.to_genius(domain_path)
        for ufun, path in zip(self.ufuns, ufun_paths):
            # Extract discount factor if ufun is discounted
            # Genius only supports exponential discounting
            discount = 1.0  # Default: no discount
            if isinstance(ufun, DiscountedUtilityFunction):
                # ExpDiscountedUFun has 'discount' attribute, LinDiscountedUFun has 'cost'
                # Genius only supports exponential discounting, so use discount if available
                discount = getattr(ufun, "discount", 1.0) or 1.0

            # Always pass discount_factor to ensure <discount_factor> tag is included
            ufun.to_genius(path, issues=self.issues, discount_factor=discount)
        return self

    def to_genius_folder(self, path: Path):
        """
        Save domain and ufun files to the `path` as XML.
        """
        from negmas.preferences.discounted import DiscountedUtilityFunction

        path.mkdir(parents=True, exist_ok=True)
        domain_name = (
            self.outcome_space.name.replace("\\", "/").split("/")[-1]
            if self.outcome_space.name
            else "domain"
        )
        ufun_names = [_.name.replace("\\", "/").split("/")[-1] for _ in self.ufuns]
        self.outcome_space.to_genius(path / domain_name)
        for ufun, name in zip(self.ufuns, ufun_names):
            # Extract discount factor if ufun is discounted
            # Genius only supports exponential discounting
            discount = 1.0  # Default: no discount
            if isinstance(ufun, DiscountedUtilityFunction):
                # ExpDiscountedUFun has 'discount' attribute, LinDiscountedUFun has 'cost'
                # Genius only supports exponential discounting, so use discount if available
                discount = getattr(ufun, "discount", 1.0) or 1.0

            # Always pass discount_factor to ensure <discount_factor> tag is included
            ufun.to_genius(path / name, issues=self.issues, discount_factor=discount)
        return self

    @property
    def n_negotiators(self) -> int:
        """The number of negotiators (utility functions) in this scenario."""
        return len(self.ufuns)

    @property
    def n_issues(self) -> int:
        """The number of negotiation issues in the outcome space."""
        return len(self.outcome_space.issues)

    @property
    def issue_names(self) -> list[str]:
        """The names of all negotiation issues in the outcome space."""
        return self.outcome_space.issue_names

    def to_numeric(self) -> Scenario:
        """
        Forces all issues in the domain to become numeric

        Remarks:
            - maps the agenda and ufuns to work correctly together
        """
        raise NotImplementedError()

    def _randomize(self) -> Scenario:
        """
        Randomizes the outcomes in a single issue scneario
        """
        shuffle(self.outcome_space.issues[0].values)
        return self

    def to_single_issue(
        self,
        numeric=False,
        stringify=True,
        randomize=False,
        recalculate_stats: bool = True,
    ) -> Scenario:
        """Converts the scenario to use a single issue containing all possible outcomes.

        Args:
            numeric: If True, the output issue will be a `ContiguousIssue`, otherwise a `DiscreteCategoricalIssue`.
            stringify: If True and `numeric` is False, the output issue will have string values.
            randomize: If True, randomize outcome order when creating the single issue.
            recalculate_stats: If True and stats exist, recalculate them after conversion.
                If False and stats exist, invalidate stats by setting them to None.

        Remarks:
            - Maps the agenda and ufuns to work correctly together.
            - Only works if the outcome space is finite.
        """
        if (
            hasattr(self.outcome_space, "issues")
            and len(self.outcome_space.issues) == 1
        ):
            return self if not randomize else self._randomize()
        outcomes = list(self.outcome_space.enumerate_or_sample())
        sos = self.outcome_space.to_single_issue(numeric, stringify)
        ufuns = []
        souts = list(sos.issues[0].all)
        for u in self.ufuns:
            if isinstance(u, DiscountedUtilityFunction):
                usave = u
                v = u.ufun
                while isinstance(v, DiscountedUtilityFunction):
                    u, v = v, v.ufun
                u.ufun = LinearAdditiveUtilityFunction(
                    values=(
                        TableFun(dict(zip(souts, [v(_) for _ in outcomes]))),
                    ),  #  (The error comes from having LRU cach for table ufun's minmax which should be OK)
                    bias=0.0,
                    reserved_value=v.reserved_value,
                    name=v.name,
                    outcome_space=sos,
                )
                # Update the outer wrapper's outcome_space to match the new single-issue space
                usave.outcome_space = sos
                ufuns.append(usave)
                continue
            ufuns.append(
                LinearAdditiveUtilityFunction(
                    values=(
                        TableFun(dict(zip(souts, [u(_) for _ in outcomes]))),
                    ),  #  (The error comes from having LRU cach for table ufun's minmax which should be OK)
                    bias=0.0,
                    reserved_value=u.reserved_value,
                    name=u.name,
                    outcome_space=sos,
                )
            )
        self.ufuns = tuple(ufuns)
        self.outcome_space = sos
        if self.stats:
            if recalculate_stats:
                self.calc_stats()
            else:
                self.stats = None
        return self if not randomize else self._randomize()

    def make_session(
        self,
        negotiators: Callable[[], Negotiator]
        | type[Negotiator]
        | list[Negotiator]
        | tuple[Negotiator, ...]
        | None = None,
        n_steps: int | float | None = None,
        time_limit: float | None = None,
        roles: list[str] | None = None,
        raise_on_failure_to_enter: bool = True,
        share_ufuns: bool = False,
        share_reserved_values: bool = False,
        **kwargs,
    ):
        """
        Generates a ready to run mechanism session for this domain.
        """
        if not self.mechanism_type:
            raise ValueError(
                "Cannot create the domain because it has no `mechanism_type`"
            )

        args = self.mechanism_params
        args.update(kwargs)
        if n_steps:
            args["n_steps"] = n_steps
        if time_limit:
            args["time_limit"] = time_limit
        m = self.mechanism_type(outcome_space=self.outcome_space, **args)
        if not negotiators:
            return m
        negs: list[Negotiator]
        if share_ufuns:
            assert len(self.ufuns) == 2, (
                "Sharing ufuns in multilateral negotiations is not yet supported"
            )
            opp_ufuns = reversed(deepcopy(self.ufuns))
            if not share_reserved_values:
                for u in opp_ufuns:
                    u.reserved_value = float("nan")
        else:
            opp_ufuns = [None] * len(self.ufuns)
        if not isinstance(negotiators, Iterable):
            negs = [
                negotiators(
                    name=ufun.name  # type: ignore We trust that the class given is a negotiator and has a name
                    if ufun.name
                    else unique_name("n").replace(".xml", "").replace(".yml", ""),
                    private_info=dict(opponent_ufun=opp_ufun) if opp_ufun else None,  # type: ignore We trust that the class given is a negotiator and has private_info
                )
                for ufun, opp_ufun in zip(self.ufuns, opp_ufuns)
            ]
        else:
            negs = list(negotiators)
        if share_ufuns:
            for neg, ou in zip(negs, opp_ufuns):
                if share_ufuns and neg.opponent_ufun is None and ou is not None:
                    neg._private_info["opponent_ufun"] = ou
        if len(self.ufuns) != len(negs) or len(negs) < 1:
            raise ValueError(
                f"Invalid ufuns ({self.ufuns}) or negotiators ({negotiators})"
            )

        if not roles:
            roles = ["negotiator"] * len(negs)
        for n, r, u in zip(negs, roles, self.ufuns):
            added = m.add(n, preferences=u, role=r)
            if not added and raise_on_failure_to_enter:
                raise ValueError(
                    f"{n.name} (of type {get_full_type_name(n.__class__)}) failed to enter the negotiation {m.name}"
                )

        return m

    def scale_min(
        self,
        to: float = 0.0,
        outcome_space: OutcomeSpace | None = None,
        recalculate_stats: bool = True,
    ) -> Scenario:
        """Scales all utility functions so their minimum value equals the given target.

        This method scales each utility function independently by finding its minimum
        over the specified outcome space and multiplying by an appropriate scale factor.

        Args:
            to: Target minimum value for all utility functions.
            outcome_space: The outcome space to use when computing min/max values.
                If None, uses each ufun's own outcome space (which should match the
                scenario's outcome space).
            recalculate_stats: If True and stats exist, recalculate them after scaling.
                If False and stats exist, invalidate stats by setting them to None.

        Returns:
            Self for method chaining.

        Note:
            Each utility function is scaled independently. This is different from
            normalize() which can perform common-scale normalization across all ufuns.
        """
        os = outcome_space if outcome_space is not None else self.outcome_space
        self.ufuns = tuple(_.scale_min_for(to, outcome_space=os) for _ in self.ufuns)
        if self.stats:
            if recalculate_stats:
                self.calc_stats()
            else:
                self.stats = None
        return self

    def scale_max(
        self,
        to: float = 1.0,
        outcome_space: OutcomeSpace | None = None,
        recalculate_stats: bool = True,
    ) -> Scenario:
        """Scales all utility functions so their maximum value equals the given target.

        This method scales each utility function independently by finding its maximum
        over the specified outcome space and multiplying by an appropriate scale factor.

        Args:
            to: Target maximum value for all utility functions.
            outcome_space: The outcome space to use when computing min/max values.
                If None, uses each ufun's own outcome space (which should match the
                scenario's outcome space).
            recalculate_stats: If True and stats exist, recalculate them after scaling.
                If False and stats exist, invalidate stats by setting them to None.

        Returns:
            Self for method chaining.

        Note:
            Each utility function is scaled independently. This is different from
            normalize() which can perform common-scale normalization across all ufuns.
        """
        os = outcome_space or self.outcome_space
        self.ufuns = tuple(_.scale_max_for(to, outcome_space=os) for _ in self.ufuns)
        if self.stats:
            if recalculate_stats:
                self.calc_stats()
            else:
                self.stats = None
        return self

    def remove_dummy_issues(self, name: str = "DUMMY_ISSUE") -> Scenario:
        """Drops placeholder single-value issues named ``name`` (default
        ``DUMMY_ISSUE``) from the outcome space and every ufun.

        The lenient Genius reader (``safe_parsing=False``) inserts a single-value
        ``DUMMY_ISSUE`` when a domain leaves an issue index empty (e.g. it numbers
        its ``<objective>`` as 1 and its issues from 2). Such an issue carries no
        negotiation choice; its only effect on a linear/affine ufun is a constant
        offset ``weight * value_function(single_value)``. This method removes it
        while folding that constant into the ufun's bias, so **all utilities are
        preserved exactly**. Only linear-additive/affine ufuns (optionally wrapped
        in discounting) are supported; scenarios without such issues are unchanged.

        Returns:
            Self for method chaining.
        """
        from negmas.preferences.crisp.linear import (
            AffineUtilityFunction,
            LinearAdditiveUtilityFunction,
        )
        from negmas.preferences.discounted import DiscountedUtilityFunction

        issues = list(self.outcome_space.issues)
        drop = [
            i
            for i, iss in enumerate(issues)
            if getattr(iss, "name", None) == name
            and not iss.is_continuous()
            and iss.cardinality == 1
        ]
        if not drop:
            return self
        keep = [i for i in range(len(issues)) if i not in drop]
        singles = {i: next(iter(issues[i].all)) for i in drop}
        new_os = make_os([issues[i] for i in keep], name=self.outcome_space.name)

        def reduce(u):
            wrappers = []
            while isinstance(u, DiscountedUtilityFunction):
                wrappers.append(u)
                u = u.ufun
            if not isinstance(
                u, (AffineUtilityFunction, LinearAdditiveUtilityFunction)
            ):
                raise TypeError(
                    f"Cannot remove dummy issues from a {type(u).__name__}; "
                    "only linear-additive/affine ufuns are supported"
                )
            values = list(u.values)
            weights = list(u.weights)
            bias = getattr(u, "_bias", 0.0) or 0.0
            offset = sum(weights[i] * float(values[i](singles[i])) for i in drop)
            new_weights = [weights[i] for i in keep]
            if isinstance(u, LinearAdditiveUtilityFunction):
                reduced = LinearAdditiveUtilityFunction(
                    values=[values[i] for i in keep],
                    weights=new_weights,
                    bias=bias + offset,
                    outcome_space=new_os,
                    name=u.name,
                    reserved_value=u.reserved_value,
                )
            else:  # AffineUtilityFunction (implicit identity value functions)
                reduced = AffineUtilityFunction(
                    weights=new_weights,
                    bias=bias + offset,
                    outcome_space=new_os,
                    name=u.name,
                    reserved_value=u.reserved_value,
                )
            for w in reversed(wrappers):
                w.ufun = reduced
                w.outcome_space = new_os
                reduced = w
            return reduced

        self.ufuns = tuple(reduce(u) for u in self.ufuns)
        self.outcome_space = new_os
        # The outcome space changed, so any cached statistics are stale.
        if self.stats:
            self.stats = None
        return self

    def normalize(
        self,
        to: tuple[float, float] = (0.0, 1.0),
        outcome_space: OutcomeSpace | None = None,
        guarantee_max: bool = True,
        guarantee_min: bool | None = None,
        independent: bool | None = None,
        common_range: bool | None = None,
        recalculate_stats: bool = True,
        normalize_reserved_values: bool = False,
        reserved_value_penalty: float | None = None,
    ) -> Scenario:
        """Normalizes all utility functions to the given range.

        Args:
            to: Target range (min, max) to normalize all utility functions to.
            outcome_space: The outcome space to use for normalization. If None, uses the scenario's outcome space.
            guarantee_max: If True, guarantees that the maximum value is exactly to[1].
            guarantee_min: If True, guarantees that the minimum value is exactly to[0].
                When None (default), automatically set to True for common_range=True, False for common_range=False.
            common_range: If True (default), normalizes all utility functions to a common scale.
                If False, normalizes each utility function independently to span the full range.
            independent: Deprecated. Use common_range instead. If True, normalizes each utility function independently.
                If False, uses common scale normalization. This parameter will be removed in a future version.
            recalculate_stats: If True and stats exist, recalculate them after normalizing.
                If False and stats exist, invalidate stats by setting them to None.
            normalize_reserved_values: If True, corrects non-finite reserved values (None, inf, -inf, NaN)
                in all utility functions before normalization.
            reserved_value_penalty: Penalty to subtract from ufun.min() when correcting reserved values.
                If None, uses DEFAULT_RESERVED_VALUE_PENALTY from negmas.common.

        Remarks:
            - If either value of `to` is `None`, then all ufuns will just be scaled to match the constraint of the other value.
            - When common_range=True (default), all utility functions are normalized to a common scale,
              ensuring that utility values are comparable across agents.
            - When common_range=False, each utility function is normalized independently to span the full range.
            - If normalize_reserved_values is True, any non-finite reserved values will be corrected before normalization.
        """
        # Correct reserved values if requested
        if normalize_reserved_values:
            from negmas.preferences.ops import correct_reserved_value

            for ufun in self.ufuns:
                if hasattr(ufun, "reserved_value"):
                    corrected_rv, was_corrected = correct_reserved_value(
                        ufun.reserved_value, ufun, eps=reserved_value_penalty, warn=True
                    )
                    if was_corrected:
                        ufun.reserved_value = corrected_rv

        # Handle parameter conflicts and deprecation
        if independent is not None and common_range is not None:
            raise ValueError(
                "Cannot specify both 'independent' and 'common_range'. "
                "Use 'common_range' only (independent is deprecated)."
            )

        # Convert parameters: common_range takes precedence
        if common_range is not None:
            normalize_independently = not common_range
        elif independent is not None:
            from negmas.warnings import deprecated

            deprecated(
                "The 'independent' parameter is deprecated. Use 'common_range' instead. "
                "independent=True is equivalent to common_range=False, and "
                "independent=False is equivalent to common_range=True."
            )
            normalize_independently = independent
        else:
            # Default: common_range=True (i.e., independent=False)
            normalize_independently = False

        # Set guarantee_min based on normalization mode if not specified
        if guarantee_min is None:
            # For common range, we want to guarantee min for proper scaling
            # For independent, we don't need it (defaults work fine)
            guarantee_min = not normalize_independently

        if normalize_independently:
            # Use scenario's outcome space if not provided
            os_for_norm = (
                outcome_space if outcome_space is not None else self.outcome_space
            )
            normalized_ufuns = []
            for ufun in self.ufuns:
                # All ufun types now support guarantee_max/guarantee_min parameters
                normalized = ufun.normalize_for(
                    to,
                    outcome_space=os_for_norm,
                    guarantee_max=guarantee_max,
                    guarantee_min=guarantee_min,
                )
                normalized_ufuns.append(normalized)
            self.ufuns = tuple(normalized_ufuns)  # type: ignore The type is correct
        else:
            # Use scenario's outcome space if not provided
            os_for_norm = (
                outcome_space if outcome_space is not None else self.outcome_space
            )
            self.ufuns = tuple(
                BaseUtilityFunction.normalize_all_for(  # type: ignore
                    ufuns=self.ufuns,
                    to=to,
                    outcome_space=os_for_norm,
                    guarantee_max=guarantee_max,
                    guarantee_min=guarantee_min,
                )
            )
        if self.stats:
            if recalculate_stats:
                self.calc_stats()
            else:
                self.stats = None
        return self

    def is_normalized(
        self,
        to: tuple[float | None, float | None] = (None, 1.0),
        positive: bool = True,
        independent: bool | None = None,
        common_range: bool | None = None,
        eps: float = 1e-6,
        finite_reserved_value: bool = False,
    ) -> bool:
        """Checks that all ufuns are normalized in the given range.

        Args:
            to: Target range (min, max) to check. None means no constraint on that bound.
            positive: If True, checks that all minimums are non-negative.
            common_range: If True (default), checks common-scale normalization (all ufuns within range,
                at least one reaches each bound). If False, checks that each ufun individually spans the full range.
            independent: Deprecated. Use common_range instead. If True, checks that each ufun individually spans the full range.
                If False, checks common-scale normalization. This parameter will be removed in a future version.
            eps: Tolerance for floating point comparisons.
            finite_reserved_value: If True, also checks that all reserved values are finite (not None, inf, -inf, or NaN).

        Returns:
            True if the scenario is normalized according to the specified criteria.
        """
        # Handle parameter conflicts and deprecation
        if independent is not None and common_range is not None:
            raise ValueError(
                "Cannot specify both 'independent' and 'common_range'. "
                "Use 'common_range' only (independent is deprecated)."
            )

        # Convert parameters: common_range takes precedence
        if common_range is not None:
            check_independently = not common_range
        elif independent is not None:
            from negmas.warnings import deprecated

            deprecated(
                "The 'independent' parameter is deprecated. Use 'common_range' instead. "
                "independent=True is equivalent to common_range=False, and "
                "independent=False is equivalent to common_range=True."
            )
            check_independently = independent
        else:
            # Default: common_range=True (i.e., independent=False)
            check_independently = False

        # Check finite reserved values if requested
        if finite_reserved_value:
            import math

            for ufun in self.ufuns:
                if hasattr(ufun, "reserved_value"):
                    rv = ufun.reserved_value
                    # Check if reserved value is non-finite
                    if rv is None or (
                        isinstance(rv, float) and (math.isinf(rv) or math.isnan(rv))
                    ):
                        return False

        mnmx = [_.minmax() for _ in self.ufuns]

        if check_independently:
            # Independent mode: Each ufun must individually span [to[0], to[1]]
            return all(
                (to[0] is None or abs(a - to[0]) < eps)
                and (to[1] is None or abs(b - to[1]) < eps)
                and (not positive or a >= -eps)
                for a, b in mnmx
            )
        else:
            # Common-scale mode: All ufuns within range, at least one reaches each bound
            mins = [a for a, _ in mnmx]
            maxs = [b for _, b in mnmx]

            # Check all ufuns are within the range
            if to[0] is not None:
                if not all(a >= to[0] - eps for a in mins):
                    return False
                # At least one ufun should reach the minimum
                if not any(abs(a - to[0]) < eps for a in mins):
                    return False

            if to[1] is not None:
                if not all(b <= to[1] + eps for b in maxs):
                    return False
                # At least one ufun should reach the maximum
                if not any(abs(b - to[1]) < eps for b in maxs):
                    return False

            # Check positivity constraint
            if positive:
                if not all(a >= -eps for a in mins):
                    return False

            return True

    def discretize(self, levels: int = 10, recalculate_stats: bool = True):
        """Discretizes all continuous issues in the outcome space.

        Args:
            levels: Number of discrete levels to create for each continuous issue.
            recalculate_stats: If True and stats exist, recalculate them after discretizing.
                If False and stats exist, invalidate stats by setting them to None.
        """
        self.outcome_space = self.outcome_space.to_discrete(levels)
        for f in self.ufuns:
            f.outcome_space = self.outcome_space
        if self.stats:
            if recalculate_stats:
                self.calc_stats()
            else:
                self.stats = None
        return self

    def remove_discounting(self, recalculate_stats: bool = True):
        """Removes time-based discounting from all utility functions.

        Args:
            recalculate_stats: If True and stats exist, recalculate them after removing discounting.
                If False and stats exist, invalidate stats by setting them to None.
        """
        self.ufuns = tuple(  # type: ignore It is the UtilityFunction, BaseUtilityFunction issue. They are equivalent here.
            [
                u.extract_base_ufun(deep=True)
                if isinstance(u, DiscountedUtilityFunction)
                else u
                for u in self.ufuns
            ]
        )
        if self.stats:
            if recalculate_stats:
                self.calc_stats()
            else:
                self.stats = None
        return self

    def remove_reserved_values(
        self, r: float = float("-inf"), recalculate_stats: bool = True
    ):
        """Replaces reserved values in all utility functions with the given value.

        Args:
            r: The value to set as the new reserved value for all utility functions.
            recalculate_stats: If True and stats exist, recalculate them after removing reserved values.
                If False and stats exist, invalidate stats by setting them to None.
        """
        for u in self.ufuns:
            u.reserved_value = r
        if self.stats:
            if recalculate_stats:
                self.calc_stats()
            else:
                self.stats = None
        return self

    def calc_stats(self, convex_hull: bool = False) -> ScenarioStats:
        """Calculates scenario statistics and stores them in the stats attribute.

        Args:
            convex_hull: If True, compute under the ``P∞`` (convex-hull /
                multiple-negotiations) evaluation model; otherwise the ordinary
                single-negotiation ``P`` model (default). See
                `calc_scenario_stats`.
        """
        self.stats = calc_scenario_stats(self.ufuns, convex_hull=convex_hull)
        return self.stats

    def calc_negotiator_metrics(
        self,
        *,
        index: int,
        trace_utils: Sequence[tuple[float, ...]] = (),
        agreement: Outcome | None = None,
        agreement_utils: Sequence[float] | None = None,
        reserved_values: Sequence[float] | None = None,
        trace_parties: Sequence[int] | None = None,
        first_offer_party: int = 0,
        trace_offers: Sequence[Outcome | None] | None = None,
        opponent_ufun: BaseUtilityFunction | None = None,
        eps: float = 1e-9,
    ) -> NegotiatorMetrics:
        """Compute per-negotiator :class:`NegotiatorMetrics` for ``index``.

        A thin wrapper around
        :func:`negmas.preferences.ops.calc_negotiator_metrics` that supplies,
        from the scenario itself, the utility functions, outcome space and
        per-party ``(min, max)`` utility ranges. Anything not derivable from the
        scenario (the offer trace, the agreement, an opponent model) is taken
        from the keyword arguments and defaults to "unavailable" (the
        corresponding metrics become ``nan``).

        Args:
            index: The negotiator (in ``self.ufuns`` order) to score.
            trace_utils: Per-offer utility tuples (one tuple per offer, holding
                every negotiator's utility for that offer). Empty by default.
            agreement: The final agreement outcome, or ``None`` if none. When
                given, ``agreement_utils`` is computed from ``self.ufuns`` if
                not supplied explicitly.
            agreement_utils: Per-negotiator utilities at the agreement. When
                ``None`` and ``agreement`` is given, derived from ``self.ufuns``.
            reserved_values: Per-negotiator reservation values. When ``None``,
                read from ``self.ufuns`` (falling back to each ufun's minimum).
            trace_parties / first_offer_party / trace_offers: Offer attribution
                and outcomes (see :func:`calc_negotiator_metrics`).
            opponent_ufun: Optional opponent-utility estimate exposed by
                negotiator ``index`` (for the ``opp_*`` metrics).
            eps: Numerical tolerance forwarded to
                :func:`calc_negotiator_metrics`.

        Returns:
            A :class:`NegotiatorMetrics` for party ``index``.
        """
        ufuns = self.ufuns
        if reserved_values is None:
            reserved_values = tuple(
                correct_reserved_value(
                    getattr(u, "reserved_value", None), u, eps=0.0, warn=False
                )[0]
                for u in ufuns
            )
        if agreement_utils is None and agreement is not None:
            agreement_utils = tuple(float(u(agreement)) for u in ufuns)
        utility_ranges = [u.minmax() for u in ufuns]
        return calc_negotiator_metrics(
            trace_utils,
            agreement_utils,
            reserved_values,
            index=index,
            utility_ranges=utility_ranges,
            trace_parties=trace_parties,
            first_offer_party=first_offer_party,
            trace_offers=trace_offers,
            outcome_space=self.outcome_space,
            opponent_ufun=opponent_ufun,
            ufuns=ufuns,
            eps=eps,
        )

    def calc_session_metrics(
        self,
        *,
        agreement: Outcome | None = None,
        agreement_utils: Sequence[float] | None = None,
        reserved_values: Sequence[float] | None = None,
        relative_time: float = 0.0,
        last_step: int = 0,
        pareto_utils: Sequence[tuple[float, ...]] | None = None,
        stats: ScenarioStats | None = None,
        convex_hull: bool = False,
    ) -> SessionMetrics:
        """Compute the negotiator-independent :class:`SessionMetrics`.

        A thin wrapper around
        :func:`negmas.preferences.ops.calc_session_metrics` that supplies, from
        the scenario itself, the per-party ``(min, max)`` utility ranges,
        reservation values and (for ``surplus_efficiency``) the Pareto-frontier
        utilities. Session metrics describe the negotiation outcome and timing
        and need no offer trace.

        Args:
            agreement: The final agreement outcome, or ``None`` if none. When
                given, ``agreement_utils`` is computed from ``self.ufuns`` if
                not supplied explicitly.
            agreement_utils: Per-negotiator utilities at the agreement. When
                ``None`` and ``agreement`` is given, derived from ``self.ufuns``.
            reserved_values: Per-negotiator reservation values. When ``None``,
                read from ``self.ufuns`` (falling back to each ufun's minimum).
            relative_time: Mechanism relative time at the end (in ``[0, 1]``).
            last_step: Final round index reached (drives ``relative_efficiency``).
            pareto_utils: Optional Pareto-frontier utility tuples for
                ``surplus_efficiency``. When ``None``, taken from ``stats``
                (computing them if needed).
            stats: Optional pre-computed :class:`ScenarioStats`. When ``None``,
                ``self.stats`` is used if available, otherwise computed via
                :func:`calc_scenario_stats` (and cached on ``self.stats``).
            convex_hull: If True (and stats must be computed here), compute them
                under the ``P∞`` (convex-hull) evaluation model.

        Returns:
            A :class:`SessionMetrics` for this negotiation.
        """
        ufuns = self.ufuns
        if reserved_values is None:
            reserved_values = tuple(
                correct_reserved_value(
                    getattr(u, "reserved_value", None), u, eps=0.0, warn=False
                )[0]
                for u in ufuns
            )
        if agreement_utils is None and agreement is not None:
            agreement_utils = tuple(float(u(agreement)) for u in ufuns)
        utility_ranges = [u.minmax() for u in ufuns]
        if pareto_utils is None:
            if stats is None:
                stats = self.stats
            if stats is None:
                stats = calc_scenario_stats(ufuns, convex_hull=convex_hull)
                self.stats = stats
            pareto_utils = stats.pareto_utils or None
        return calc_session_metrics(
            agreement_utils,
            reserved_values,
            utility_ranges=utility_ranges,
            relative_time=relative_time,
            last_step=last_step,
            pareto_utils=pareto_utils,
        )

    def calc_full_metrics(
        self,
        *,
        trace_utils: Sequence[tuple[float, ...]] = (),
        agreement: Outcome | None = None,
        agreement_utils: Sequence[float] | None = None,
        reserved_values: Sequence[float] | None = None,
        relative_time: float = 0.0,
        last_step: int = 0,
        trace_parties: Sequence[int] | None = None,
        first_offer_party: int = 0,
        trace_offers: Sequence[Outcome | None] | None = None,
        opponent_ufuns: Sequence[BaseUtilityFunction | None] | None = None,
        stats: ScenarioStats | None = None,
        max_dist: float | None = None,
        convex_hull: bool = False,
        eps: float = 1e-9,
    ) -> FullMetrics:
        """Compute the :class:`FullMetrics` (optimality + session + per-negotiator).

        A thin wrapper around :func:`negmas.preferences.ops.calc_full_metrics`
        that supplies, from the scenario itself, the utility functions, outcome
        space, per-party ``(min, max)`` utility ranges, reservation values and
        scenario statistics (so the solution-concept ``optimality`` block is
        populated). Anything not derivable from the scenario (the offer trace,
        the agreement, relative time/rounds, opponent models) is taken from the
        keyword arguments and defaults to "unavailable" (``nan``).

        Args:
            trace_utils: Per-offer utility tuples (one tuple per offer, holding
                every negotiator's utility for that offer). Empty by default.
            agreement: The final agreement outcome, or ``None`` if none.
            agreement_utils: Per-negotiator utilities at the agreement. When
                ``None`` and ``agreement`` is given, derived from ``self.ufuns``.
            reserved_values: Per-negotiator reservation values. When ``None``,
                read from ``self.ufuns``.
            relative_time / last_step: Mechanism timing.
            trace_parties / first_offer_party / trace_offers: Offer attribution
                and outcomes.
            opponent_ufuns: Optional per-negotiator opponent-utility estimates
                (``opponent_ufuns[i]`` for negotiator ``i``).
            stats: Optional pre-computed :class:`ScenarioStats`. When ``None``,
                ``self.stats`` is used if available, otherwise computed via
                :func:`calc_scenario_stats` (and cached on ``self.stats``).
            max_dist: Optional max utility-space distance for the optimality
                normalisation; when ``None``, :func:`estimate_max_dist` is used.
            convex_hull: If True (and stats must be computed here), compute them
                under the ``P∞`` (convex-hull) evaluation model.
            eps: Numerical tolerance forwarded to :func:`calc_negotiator_metrics`.

        Returns:
            A :class:`FullMetrics` for this negotiation.
        """
        ufuns = self.ufuns
        if reserved_values is None:
            reserved_values = tuple(
                correct_reserved_value(
                    getattr(u, "reserved_value", None), u, eps=0.0, warn=False
                )[0]
                for u in ufuns
            )
        if agreement_utils is None and agreement is not None:
            agreement_utils = tuple(float(u(agreement)) for u in ufuns)
        utility_ranges = [u.minmax() for u in ufuns]
        if stats is None:
            stats = self.stats
        if stats is None:
            stats = calc_scenario_stats(ufuns, convex_hull=convex_hull)
            self.stats = stats
        if max_dist is None:
            max_dist = estimate_max_dist(ufuns)
        return calc_full_metrics(
            trace_utils,
            agreement_utils,
            reserved_values,
            utility_ranges=utility_ranges,
            relative_time=relative_time,
            last_step=last_step,
            trace_parties=trace_parties,
            first_offer_party=first_offer_party,
            trace_offers=trace_offers,
            outcome_space=self.outcome_space,
            ufuns=ufuns,
            opponent_ufuns=opponent_ufuns,
            stats=stats,
            max_dist=max_dist,
            eps=eps,
        )

    def calc_standard_info(self, calc_rational: bool = True) -> dict[str, Any]:
        """Calculate and store standard scenario information metrics.

        Computes basic statistics about the negotiation scenario and stores them in
        the scenario's info dictionary. The metrics include:

        - n_negotiators: Number of negotiators
        - n_outcomes: Total number of outcomes
        - n_issues: Number of negotiation issues
        - rational_fraction: Fraction of outcomes with positive utility for all parties
        - opposition_level: Conflict measure between negotiators (0=no conflict, higher=more conflict)

        Returns:
            Dictionary containing the calculated information metrics.

        Examples:
            >>> from negmas import make_issue, make_os
            >>> from negmas.preferences import LinearUtilityFunction
            >>> issues = [make_issue([0, 1, 2], "x")]
            >>> os = make_os(issues)
            >>> u1 = LinearUtilityFunction(weights=[1.0], outcome_space=os)
            >>> u2 = LinearUtilityFunction(weights=[0.5], outcome_space=os)
            >>> scenario = Scenario(outcome_space=os, ufuns=[u1, u2])
            >>> info = scenario.calc_standard_info()
            >>> info["n_negotiators"]
            2
            >>> info["n_outcomes"]
            3
            >>> info["n_issues"]
            1
        """
        info = calc_standard_info(
            self.ufuns, outcome_space=self.outcome_space, calc_rational=calc_rational
        )
        self.info.update(info)
        return info

    def rotate_ufuns(self, n: int = 1, rotate_info: bool = True) -> Scenario:
        """Creates a new scenario with utility functions rotated by n positions.

        This method is useful for creating variants of scenarios where negotiators
        swap positions, commonly used in tournament testing to evaluate negotiators
        in different roles (e.g., buyer vs seller).

        Args:
            n: Number of positions to rotate. Default is 1 (rotate right by one position).
                Can be negative to rotate left. The rotation is modulo len(ufuns).
            rotate_info: If True, rotate private info entries in the same way as ufuns.
                Only affects info entries that are lists/tuples matching the number of ufuns.

        Returns:
            A new Scenario with rotated utility functions and updated stats/info.

        Notes:
            - The outcome space remains unchanged (outcomes are not rotated).
            - Stats are rotated to match the new ufun order:
              * All _utils values (utility tuples) are rotated
              * All _outcomes values (outcome objects) remain the same
              * utility_ranges list is rotated to match new ufun positions
            - Info dict is deep copied. If rotate_info=True, any list/tuple values
              with length matching len(ufuns) are also rotated.
            - The source path is cleared since this is a derived scenario.
            - Mechanism type and params are preserved.

        Examples::

            scenario = Scenario(outcome_space=os, ufuns=(u0, u1, u2))
            # Rotate right by 1: (u0, u1, u2) -> (u2, u0, u1)
            rotated = scenario.rotate_ufuns(1)
            assert rotated.ufuns == (u2, u0, u1)

            # Rotate left by 1: (u0, u1, u2) -> (u1, u2, u0)
            rotated = scenario.rotate_ufuns(-1)
            assert rotated.ufuns == (u1, u2, u0)
        """
        from copy import deepcopy

        n_ufuns = len(self.ufuns)
        if n_ufuns == 0:
            return deepcopy(self)

        # Normalize rotation amount
        n = n % n_ufuns
        if n == 0:
            # No rotation needed
            return deepcopy(self)

        # Rotate ufuns: move last n elements to the front
        rotated_ufuns = self.ufuns[-n:] + self.ufuns[:-n]

        # Helper to rotate a tuple/list of values
        def rotate_sequence(seq):
            if not seq or len(seq) != n_ufuns:
                return seq
            return type(seq)(list(seq[-n:]) + list(seq[:-n]))

        # Rotate stats if present
        rotated_stats = None
        if self.stats:
            # Rotate utility_ranges
            rotated_ranges = rotate_sequence(self.stats.utility_ranges)

            # Helper to rotate utility tuples in a list
            def rotate_util_tuples(util_list):
                if not util_list:
                    return util_list
                return [rotate_sequence(u) for u in util_list]

            # Rotate all _utils fields (outcomes stay the same)
            rotated_stats = ScenarioStats(
                opposition=self.stats.opposition,  # Scalar, doesn't change
                utility_ranges=rotated_ranges,
                pareto_utils=tuple(rotate_util_tuples(self.stats.pareto_utils))
                if self.stats.pareto_utils
                else tuple(),
                pareto_outcomes=self.stats.pareto_outcomes[:],  # Unchanged
                nash_utils=rotate_util_tuples(self.stats.nash_utils),
                nash_outcomes=self.stats.nash_outcomes[:],  # Unchanged
                kalai_utils=rotate_util_tuples(self.stats.kalai_utils),
                kalai_outcomes=self.stats.kalai_outcomes[:],  # Unchanged
                modified_kalai_utils=rotate_util_tuples(
                    self.stats.modified_kalai_utils
                ),
                modified_kalai_outcomes=self.stats.modified_kalai_outcomes[
                    :
                ],  # Unchanged
                max_welfare_utils=rotate_util_tuples(self.stats.max_welfare_utils),
                max_welfare_outcomes=self.stats.max_welfare_outcomes[:],  # Unchanged
                max_relative_welfare_utils=rotate_util_tuples(
                    self.stats.max_relative_welfare_utils
                ),
                max_relative_welfare_outcomes=self.stats.max_relative_welfare_outcomes[
                    :
                ],  # Unchanged
                ks_utils=rotate_util_tuples(self.stats.ks_utils),
                ks_outcomes=self.stats.ks_outcomes[:],  # Unchanged
                modified_ks_utils=rotate_util_tuples(self.stats.modified_ks_utils),
                modified_ks_outcomes=self.stats.modified_ks_outcomes[:],  # Unchanged
            )

        # Rotate info if requested
        rotated_info = deepcopy(self.info)
        if rotate_info and rotated_info:
            for key, value in rotated_info.items():
                if isinstance(value, (list, tuple)) and len(value) == n_ufuns:
                    rotated_info[key] = rotate_sequence(value)

        # Create new scenario (source is cleared since this is derived)
        return Scenario(
            outcome_space=self.outcome_space,  # Shared, not copied
            ufuns=rotated_ufuns,
            mechanism_type=self.mechanism_type,
            mechanism_params=deepcopy(self.mechanism_params),
            info=rotated_info,
            stats=rotated_stats,
            name=self.name,  # Keep the same name
            source=None,  # Clear source since this is a derived scenario
        )

    def calc_extra_stats(
        self, max_cardinality: int = STATS_MAX_CARDINALITY, convex_hull: bool = False
    ) -> dict[str, Any]:
        """
        Calculates and returns several stats corresponding to the domain

        Args:
            max_cardinality (int): The maximum number of outcomes considered when calculating the stats.
            convex_hull: If True, compute the frontier and Nash points under the
                ``P∞`` (convex-hull) evaluation model; otherwise the ordinary
                single-negotiation ``P`` model (default). When True, the Nash
                solution is a mixture point and ``nash_outcome`` is None.

        Returns:
            A dictionary with the compiled stats
        """
        outcome_space, ufuns = self.outcome_space, self.ufuns
        outcomes = tuple(
            outcome_space.enumerate_or_sample(max_cardinality=max_cardinality)
        )
        minmax = [u.minmax() for u in ufuns]
        if self.stats is None:
            if convex_hull:
                import numpy as _np

                all_utils = _np.array(
                    [[float(u(o)) for u in ufuns] for o in outcomes], dtype=float
                )
                if all_utils.size:
                    pidx = pareto_frontier_convex_hull(all_utils, sort_by_welfare=True)
                    frontier_utils = tuple(tuple(all_utils[i]) for i in pidx)
                    frontier_indices = tuple(int(i) for i in pidx)
                else:
                    frontier_utils, frontier_indices = tuple(), tuple()
                frontier_outcomes = tuple(
                    outcomes[_] for _ in frontier_indices if _ is not None
                )
                nash_u, _, _ = nash_point_convex_hull(
                    ufuns, points=all_utils, outcome_space=outcome_space
                )
                nash_utils = nash_u if nash_u else None
                nash_outcome = None
                kalai_u, _, _ = kalai_point_convex_hull(
                    ufuns,
                    points=all_utils,
                    outcome_space=outcome_space,
                    subtract_reserved_value=True,
                )
                kalai_utils = kalai_u if kalai_u else None
                kalai_outcome = None
                ks_u, _, _ = ks_point_convex_hull(
                    ufuns,
                    points=all_utils,
                    outcome_space=outcome_space,
                    subtract_reserved_value=True,
                )
                ks_utils = ks_u if ks_u else None
                ks_outcome = None
                _welfare = max_welfare_points_convex_hull(
                    ufuns, points=all_utils, outcome_space=outcome_space
                )
                if _welfare:
                    welfare_utils, _widx = _welfare[0]
                    welfare_outcome = outcomes[int(_widx)]
                else:
                    welfare_utils, welfare_outcome = None, None
            else:
                frontier_utils, frontier_indices = pareto_frontier(
                    ufuns, outcomes=outcomes, sort_by_welfare=True
                )
                frontier_outcomes = tuple(
                    outcomes[_] for _ in frontier_indices if _ is not None
                )
                pts = nash_points(ufuns, frontier_utils, outcome_space=outcome_space)
                nash_utils, nash_indx = pts[0] if pts else (None, None)
                nash_outcome = frontier_outcomes[nash_indx] if nash_indx else None
                kpts = kalai_points(
                    ufuns,
                    frontier_utils,
                    outcome_space=outcome_space,
                    subtract_reserved_value=True,
                )
                kalai_utils, kalai_indx = kpts[0] if kpts else (None, None)
                kalai_outcome = (
                    frontier_outcomes[kalai_indx] if kalai_indx is not None else None
                )
                kpts = ks_points(
                    ufuns,
                    frontier_utils,
                    outcome_space=outcome_space,
                    subtract_reserved_value=True,
                )
                ks_utils, ks_indx = kpts[0] if kpts else (None, None)
                ks_outcome = frontier_outcomes[ks_indx] if ks_indx is not None else None
                wpts = max_welfare_points(
                    ufuns, frontier_utils, outcome_space=outcome_space
                )
                welfare_utils, welfare_indx = wpts[0] if wpts else (None, None)
                welfare_outcome = (
                    frontier_outcomes[welfare_indx]
                    if welfare_indx is not None
                    else None
                )
            opposition = opposition_level(
                ufuns,
                max_utils=tuple(_[1] for _ in minmax),  #
                outcomes=outcomes,
                max_tests=max_cardinality,
            )
        else:
            frontier_utils = self.stats.pareto_utils
            frontier_outcomes = self.stats.pareto_outcomes
            nash_utils = self.stats.nash_utils
            nash_outcome = self.stats.nash_outcomes
            kalai_utils = self.stats.kalai_utils
            kalai_outcome = self.stats.kalai_outcomes
            ks_utils = self.stats.ks_utils
            ks_outcome = self.stats.ks_outcomes
            welfare_utils = self.stats.max_welfare_utils
            welfare_outcome = self.stats.max_welfare_outcomes
            opposition = self.stats.opposition
        nu, no, ol, cl, wl, fu, fo = (
            dict(),
            dict(),
            dict(),
            dict(),
            dict(),
            dict(),
            dict(),
        )
        ku, ko, ksu, kso, mu, mo = (dict(), dict(), dict(), dict(), dict(), dict())
        for i, u1 in enumerate(ufuns):
            if not u1:
                continue
            for j, u2 in enumerate(ufuns[i + 1 :]):
                if not u2:
                    continue
                us = (u1, u2)
                if convex_hull:
                    import numpy as _np

                    pair_utils = _np.array(
                        [[float(u(o)) for u in us] for o in outcomes], dtype=float
                    )
                    if pair_utils.size:
                        pidx = pareto_frontier_convex_hull(
                            pair_utils, sort_by_welfare=True
                        )
                        fu_ = tuple(tuple(pair_utils[i]) for i in pidx)
                        findx = tuple(int(i) for i in pidx)
                    else:
                        fu_, findx = tuple(), tuple()
                    foutcomes_ = [outcomes[i] for i in findx]
                    fu[(u1.name, u2.name)], fo[(u1.name, u2.name)] = (
                        fu_,
                        [outcomes[_] for _ in findx],
                    )
                    nash_u, _, _ = nash_point_convex_hull(
                        us,
                        points=pair_utils,
                        outcomes=outcomes,  # type: ignore
                    )
                    nu[(u1.name, u2.name)] = nash_u if nash_u else None
                    no[(u1.name, u2.name)] = None
                    kalai_u, _, _ = kalai_point_convex_hull(
                        us,
                        points=pair_utils,
                        outcomes=outcomes,  # type: ignore
                        subtract_reserved_value=True,
                    )
                    ku[(u1.name, u2.name)] = kalai_u if kalai_u else None
                    ko[(u1.name, u2.name)] = None
                    ks_u, _, _ = ks_point_convex_hull(
                        us,
                        points=pair_utils,
                        outcomes=outcomes,  # type: ignore
                        subtract_reserved_value=True,
                    )
                    ksu[(u1.name, u2.name)] = ks_u if ks_u else None
                    kso[(u1.name, u2.name)] = None
                    _wpair = max_welfare_points_convex_hull(
                        us,
                        points=pair_utils,
                        outcomes=outcomes,  # type: ignore
                    )
                    if _wpair:
                        mu[(u1.name, u2.name)] = _wpair[0][0]
                        mo[(u1.name, u2.name)] = outcomes[int(_wpair[0][1])]
                    else:
                        mu[(u1.name, u2.name)] = None
                        mo[(u1.name, u2.name)] = None
                else:
                    fu_, findx = pareto_frontier(
                        us,  # type: ignore
                        outcomes=outcomes,
                        sort_by_welfare=True,
                    )
                    foutcomes_ = [outcomes[i] for i in findx]
                    fu[(u1.name, u2.name)], fo[(u1.name, u2.name)] = (
                        fu_,
                        [outcomes[_] for _ in findx],
                    )
                    pts = nash_points((u1, u2), fu_, outcomes=outcomes)  # type: ignore
                    nu[(u1.name, u2.name)], nindx = pts[0] if pts else (None, None)
                    no[(u1.name, u2.name)] = foutcomes_[nindx] if nindx else None
                    kpts = kalai_points(
                        (u1, u2),  # type: ignore
                        fu_,
                        outcomes=outcomes,
                        subtract_reserved_value=True,
                    )
                    ku[(u1.name, u2.name)], kindx = kpts[0] if kpts else (None, None)
                    ko[(u1.name, u2.name)] = (
                        foutcomes_[kindx] if kindx is not None else None
                    )
                    kpts = ks_points(
                        (u1, u2),  # type: ignore
                        fu_,
                        outcomes=outcomes,
                        subtract_reserved_value=True,
                    )
                    ksu[(u1.name, u2.name)], ksindx = kpts[0] if kpts else (None, None)
                    kso[(u1.name, u2.name)] = (
                        foutcomes_[ksindx] if ksindx is not None else None
                    )
                    wpts = max_welfare_points(
                        (u1, u2),  # type: ignore
                        fu_,
                        outcomes=outcomes,
                    )
                    mu[(u1.name, u2.name)], mindx = wpts[0] if wpts else (None, None)
                    mo[(u1.name, u2.name)] = (
                        foutcomes_[mindx] if mindx is not None else None
                    )
                ol[(u1.name, u2.name)] = opposition_level(
                    (u1, u2),  # type: ignore
                    outcomes=outcomes,
                    max_utils=(minmax[i][1], minmax[j][1]),
                    max_tests=max_cardinality,
                )
                cl[(u1.name, u2.name)] = conflict_level(
                    u1, u2, outcomes=outcomes, max_tests=max_cardinality
                )
                wl[(u1.name, u2.name)] = winwin_level(
                    u1, u2, outcomes=outcomes, max_tests=max_cardinality
                )

        return dict(
            frontier_utils=frontier_utils,
            frontier_outcomes=frontier_outcomes,
            nash_utils=nash_utils,
            nash_outcome=nash_outcome,
            kalai_utils=kalai_utils,
            kalai_outcome=kalai_outcome,
            ks_utils=ks_utils,
            ks_outcome=ks_outcome,
            max_welfare_utils=welfare_utils,
            max_welfare_outcome=welfare_outcome,
            opposition_level=opposition,
            bilateral_nash_utils=nu,
            bilateral_nash_outcome=no,
            bilateral_kalai_utils=ku,
            bilateral_kalai_outcome=ko,
            bilateral_ks_utils=ksu,
            bilateral_ks_outcome=kso,
            bilateral_max_welfare_utils=mu,
            bilateral_max_welfare_outcome=mo,
            bilateral_conflict_level=cl,
            bilateral_opposition_level=ol,
            bilateral_winwin_levl=wl,
            bilateral_frontier_utils=fu,
            bilateral_frontier_outcomes=fo,
        )

    def serialize(self) -> dict[str, Any]:
        """
        Converts the current scenario into a serializable dict.

        Remarks:
            Rturns a dictionary with the following keys:
                - domain: The agenda/outcome-space
                - ufuns: A list of utility functions
        """

        def get_name(x, default):
            """Extracts a clean name from a path-like string."""
            if not x:
                return str(default)
            # Handle both forward and back slashes for cross-platform compatibility
            return x.replace("\\", "/").split("/")[-1].replace(".xml", "")

        def adjust(
            d,
            default_name,
            remove_dunder=False,
            adjust_name=True,
            ignored=("id", "n_values", "outcome_space"),
            rename={PYTHON_CLASS_IDENTIFIER: "type"},
        ):
            """Transforms a serialized dict for cleaner output format."""
            if isinstance(d, list) or isinstance(d, tuple):
                return [
                    adjust(_, default_name, remove_dunder, adjust_name, ignored)
                    for _ in d
                ]
            if not isinstance(d, dict):
                return d
            if adjust_name and "name" in d:
                d["name"] = get_name(d["name"], default_name)
            if d.get(PYTHON_CLASS_IDENTIFIER, "").startswith("negmas."):
                d[PYTHON_CLASS_IDENTIFIER] = _short_negmas_type_name(
                    d[PYTHON_CLASS_IDENTIFIER]
                )
            for old, new in rename.items():
                if old in d.keys():
                    d[new] = d[old]
                    del d[old]
            for i in ignored:
                if i in d.keys():
                    del d[i]
            for k, v in d.items():
                d[k] = adjust(
                    v,
                    default_name,
                    remove_dunder=remove_dunder,
                    adjust_name=False,
                    ignored=ignored,
                )
            if not remove_dunder:
                return d
            d = {k: v for k, v in d.items() if not k.startswith("__")}
            return d

        domain = adjust(
            serialize(
                self.outcome_space, shorten_type_field=False, add_type_field=True
            ),
            "domain",
        )
        ufuns = [
            adjust(serialize(u, shorten_type_field=False, add_type_field=True), i)
            for i, u in enumerate(self.ufuns)
        ]
        return dict(domain=domain, ufuns=ufuns)

    def to_yaml(self, folder: Path | str) -> None:
        """
        Saves the scenario as yaml
        Args:
            folder: The destination path
        """
        self.dumpas(folder, "yml")

    def to_json(self, folder: Path | str) -> None:
        """
        Saves the scenario as json
        Args:
            folder: The destination path
        """
        self.dumpas(folder, "json")

    def save_info(self, folder: Path | str, type: str = "yaml") -> None:
        f"""
        Save info to the given path under {INFO_FILE_NAME}

        Args:
            folder: Destination folder path.
            type: File format ("yml", "json", or "yaml"). Default is "yaml".
        """
        if not self.info:
            return
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        dump(self.info, folder / f"{INFO_FILE_NAME}.{type}")

    def save_stats(
        self,
        folder: Path | str,
        compact: bool = False,
        include_pareto_frontier: bool = True,
    ) -> None:
        f"""
        Save stats to the given path under {STATS_FILE_NAME}

        Args:
            folder: Destination folder path.
            compact: If True, use compact JSON formatting.
            include_pareto_frontier: If True, include pareto_utils and pareto_outcomes
                in stats.json. If False, exclude them to save disk space. Default is True.
        """
        if not self.stats:
            return
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        dump(
            self.stats.to_dict(include_pareto_frontier=include_pareto_frontier),
            folder / STATS_FILE_NAME,
            compact=compact,
        )

    def _inverse_cache_keys(self) -> list[str] | None:
        """One cache key per ufun, or ``None`` if the ufuns cannot be keyed safely.

        Keys are the ufuns' *serialized names* — the same stems `dumpas` uses for
        their files. Positional keys would be wrong: ufun files are read back in
        sorted-filename order, so ``Scenario.ufuns`` is generally **not** in the
        same order after a save/load round-trip.

        Returns:
            The list of keys, or ``None`` when the names are missing or not
            unique (in which case inverse caching is skipped entirely rather than
            risk attaching a cache to the wrong ufun).
        """
        try:
            names = [str(u["name"]) for u in self.serialize()["ufuns"]]
        except Exception:  # pragma: no cover - defensive
            return None
        if len(names) != len(self.ufuns) or len(set(names)) != len(names):
            return None
        if any(not n for n in names):
            return None
        return names

    def save_inverses(
        self,
        folder: Path | str,
        verbose: bool = False,
        configs: Iterable[dict] | None = None,
    ) -> int:
        """Builds (if needed) and saves each ufun's inverse under ``folder``.

        Args:
            folder: The scenario folder. Caches are written to its ``_inverses``
                subfolder.
            verbose: If True, print why a ufun could not be cached.
            configs: The inverter configurations to build and cache. Defaults to
                `DEFAULT_INVERSE_CONFIGS`. Each is a kwargs dict forwarded to
                `invert`; configurations producing identical arrays are stored once.

        Returns:
            The number of inverses actually written.

        Remarks:
            - Ufuns that cannot be safely cached (non-stationary, constrained, or
              inverted by an implementation without persistence support) are
              skipped silently; the rest are still saved.
        """
        from negmas.preferences.inv_ufun.persistence import (
            DEFAULT_INVERSE_CONFIGS,
            can_cache_inverse,
            save_inverter,
        )

        keys = self._inverse_cache_keys()
        if keys is None:
            if verbose:
                print("Not caching inverses: ufun names are missing or not unique")
            return 0
        if configs is None:
            configs = DEFAULT_INVERSE_CONFIGS
        n = 0
        for i, (u, key) in enumerate(zip(self.ufuns, keys)):
            ok, reason = can_cache_inverse(u)
            if not ok:
                if verbose:
                    print(f"Not caching the inverse of ufun {i}: {reason}")
                continue
            for config in configs:
                try:
                    inverter = u.invert(**config)
                except Exception as e:  # pragma: no cover - defensive
                    if verbose:
                        print(f"Failed to invert ufun {i} with {config}: {e}")
                    continue
                if save_inverter(folder, u, inverter, key):
                    n += 1
                elif verbose:
                    print(f"Inverter for ufun {i} does not support persistence")
        return n

    def attach_inverses(self, folder: Path | str) -> bool:
        """Points each ufun at the saved inverses in ``folder``, if any exist.

        Nothing is read from disk here: each ufun merely records where its cache
        lives, and loads it lazily on the first call to `invert`.

        Returns:
            True if a cache folder was found and attached.
        """
        from negmas.preferences.inv_ufun.persistence import INVERSE_FOLDER_NAME

        folder = Path(folder)
        if not (folder / INVERSE_FOLDER_NAME).is_dir():
            return False
        keys = self._inverse_cache_keys()
        if keys is None:
            return False
        for u, key in zip(self.ufuns, keys):
            u.attach_inverse_cache(folder, key)
        return True

    def _maybe_attach_inverses(
        self, path: PathLike | str, load_cached_inverse: bool
    ) -> Scenario:
        """Attaches saved inverses when explicitly requested. Returns ``self``.

        Shared by every loader so that ``load_cached_inverse`` means the same
        thing everywhere: nothing is read from disk unless the caller asked.
        """
        if load_cached_inverse:
            folder = Path(path)
            self.attach_inverses(folder if folder.is_dir() else folder.parent)
        return self

    def has_saved_inverses(self, folder: Path | str | None = None) -> bool:
        """Whether saved inverses exist in ``folder`` (defaults to this scenario's source)."""
        from negmas.preferences.inv_ufun.persistence import INVERSE_FOLDER_NAME

        if folder is None:
            folder = self._source_folder()
        if folder is None:
            return False
        return (Path(folder) / INVERSE_FOLDER_NAME).is_dir()

    def _source_folder(self) -> Path | None:
        """The folder this scenario was loaded from, or None."""
        if self.source is None:
            return None
        source = self.source[0] if isinstance(self.source, tuple) else self.source
        return source if source.is_dir() else source.parent

    def dumpas(
        self,
        folder: Path | str,
        type="yml",
        compact: bool = False,
        save_stats=True,
        save_info=True,
        save_plot=False,
        include_pareto_frontier: bool = True,
        include_pareto_utils: bool | None = None,
        include_pareto_outcomes: bool | None = None,
        plot_extension: str | None = None,
        plot_kwargs: dict | None = None,
        save_inverse: bool = False,
    ) -> None:
        """
        Dumps the scenario in the given file format.

        Args:
            folder: Destination folder path.
            type: File format ("yml", "json", or "xml").
            compact: If True, use compact JSON formatting.
            save_stats: If True, save scenario statistics to stats.json.
            save_info: If True, save scenario info to info file.
            save_plot: If True, save utility space plots. Default is False.
            include_pareto_frontier: If True, include pareto_utils and pareto_outcomes
                in stats.json. If False, exclude them to save disk space. Default is True.
            include_pareto_utils: If specified, controls inclusion of pareto_utils independently.
                If None, falls back to include_pareto_frontier value.
            include_pareto_outcomes: If specified, controls inclusion of pareto_outcomes independently.
                If None, falls back to include_pareto_frontier value.
            plot_extension: File extension for plots (e.g., 'png', 'jpg', 'svg', 'pdf', 'webp').
                If None, uses DEFAULT_IMAGE_FORMAT from negmas.plots.util (currently 'webp').
            plot_kwargs: Additional keyword arguments to pass to the plot() method. Default is None.
            save_inverse: If True, each ufun's inverse is computed (if needed) and
                cached under ``<folder>/_inverses`` so later loads of this scenario
                can skip inversion entirely. Default is False — inverse caching is
                always opt-in, because reusing a stale inverse silently corrupts
                negotiations.

        Remarks:
            - When ``save_inverse`` is False, any inverse cache already present in
              ``folder`` is **deleted**, so a cache can never outlive the scenario
              it was built for.
        """
        if type.startswith("."):
            type = type[1:]
        folder = Path(folder)
        if type == "xml":
            self.to_genius_folder(folder)
            if save_plot and len(self.ufuns) >= 2:
                kwargs = plot_kwargs or {}
                if plot_extension is not None:
                    kwargs["ext"] = plot_extension
                self.save_plots(folder, **kwargs)
            self._write_inverses(folder, save_inverse)
            return
        folder.mkdir(parents=True, exist_ok=True)
        serialized = self.serialize()
        dump(serialized["domain"], folder / f"{serialized['domain']['name']}.{type}")
        for u in serialized["ufuns"]:
            dump(u, folder / f"{u['name']}.{type}", sort_keys=True, compact=compact)
        if self.info and save_info:
            dump(self.info, folder / f"{INFO_FILE_NAME}.{type}")
        if self.stats and save_stats:
            dump(
                self.stats.to_dict(
                    include_pareto_frontier=include_pareto_frontier,
                    include_pareto_utils=include_pareto_utils,
                    include_pareto_outcomes=include_pareto_outcomes,
                ),
                folder / STATS_FILE_NAME,
            )
        if save_plot and len(self.ufuns) >= 2:
            kwargs = plot_kwargs or {}
            if plot_extension is not None:
                kwargs["ext"] = plot_extension
            self.save_plots(folder, **kwargs)
        self._write_inverses(folder, save_inverse)

    def _write_inverses(self, folder: Path, save_inverse: bool) -> None:
        """Saves or deletes the inverse cache for a just-written scenario folder."""
        from negmas.preferences.inv_ufun.persistence import remove_saved_inverses

        if save_inverse:
            self.save_inverses(folder)
        else:
            remove_saved_inverses(folder)

    def update(
        self,
        compact: bool = False,
        save_stats=True,
        save_info=True,
        save_plot=False,
        include_pareto_frontier: bool = True,
        include_pareto_utils: bool | None = None,
        include_pareto_outcomes: bool | None = None,
        plot_extension: str | None = None,
        plot_kwargs: dict | None = None,
        save_inverse: bool | None = None,
    ) -> bool:
        """
        Updates the scenario at its source location.

        Args:
            compact: If True, use compact JSON formatting.
            save_stats: If True, save scenario statistics to stats.json.
            save_info: If True, save scenario info to info file.
            save_plot: If True, save utility space plots. Default is False.
            include_pareto_frontier: If True, include both pareto_utils and pareto_outcomes
                in stats.json. If False, exclude both. This is overridden by the more
                specific include_pareto_utils and include_pareto_outcomes parameters.
            include_pareto_utils: If specified, controls inclusion of pareto_utils independently.
                If None, uses the value of include_pareto_frontier.
            include_pareto_outcomes: If specified, controls inclusion of pareto_outcomes independently.
                If None, uses the value of include_pareto_frontier.
            plot_extension: File extension for plots (e.g., 'png', 'jpg', 'svg', 'pdf', 'webp').
                If None, uses DEFAULT_IMAGE_FORMAT from negmas.plots.util (currently 'webp').
            plot_kwargs: Additional keyword arguments to pass to the plot() method. Default is None.

            save_inverse: Whether to save cached inverses. ``None`` (the default)
                *preserves* whatever is already there: the cache is rewritten if
                the source folder already has one and left absent otherwise. Pass
                True/False to force.

        Returns:
            True if successfully saved, False if no source is available.

        Remarks:
            - Only works if the scenario has a source (was loaded from somewhere).
            - If source is a folder, saves to that folder.
            - If source is a single file, saves to the parent directory of that file.
            - If source is a tuple of files, saves to the parent directory of the first file.
            - Auto-detects format based on source file extension (yml, json, xml).
        """
        if self.source is None:
            return False

        # Determine folder and format based on source
        if isinstance(self.source, tuple):
            # Multiple files: use parent of first file (domain file)
            folder = self.source[0].parent
            file_ext = self.source[0].suffix.lstrip(".")
        else:
            # Single path (either folder or file)
            if self.source.is_dir():
                folder = self.source
                # Try to detect format from existing files
                file_ext = "yml"  # default
                for ext in ("yml", "yaml", "json", "xml"):
                    if any(folder.glob(f"*.{ext}")):
                        file_ext = ext
                        break
            else:
                # Single file: use parent as folder
                folder = self.source.parent
                file_ext = self.source.suffix.lstrip(".")

        # Default to yml if no extension detected
        if not file_ext or file_ext not in ("yml", "yaml", "json", "xml"):
            file_ext = "yml"

        # Preserve an existing inverse cache unless explicitly told otherwise:
        # update() must never silently delete an expensive cache the user asked for.
        if save_inverse is None:
            save_inverse = self.has_saved_inverses(folder)

        # Use dumpas to save
        self.dumpas(
            folder=folder,
            type=file_ext,
            compact=compact,
            save_stats=save_stats,
            save_info=save_info,
            save_plot=save_plot,
            include_pareto_frontier=include_pareto_frontier,
            include_pareto_utils=include_pareto_utils,
            include_pareto_outcomes=include_pareto_outcomes,
            plot_extension=plot_extension,
            plot_kwargs=plot_kwargs,
            save_inverse=save_inverse,
        )
        return True

    def load_info_file(self, file: Path):
        """Loads scenario info from a specific file path."""
        if not file.is_file():
            return self
        self.info = load(file)
        return self

    def load_info(self, folder: PathLike | str):
        """Loads scenario info from a folder, searching for supported formats."""
        for ext in ("yaml", "yml", "json"):
            path = Path(folder) / f"{INFO_FILE_NAME}.{ext}"
            if not path.is_file():
                continue
            self.info = load(path)
            break
        return self

    def load_stats_file(self, file: Path, calc_pareto_if_missing: bool = False):
        """Load stats file.

        Args:
            file: File path to load stats from.
            calc_pareto_if_missing: If True and the loaded stats have no pareto frontier
                data, calculate it using this scenario's utility functions.

        Returns:
            Self for method chaining.

        Notes:
            Handles stats files that may have been saved without pareto frontier data
            (when include_pareto_frontier=False was used during saving).

            When calc_pareto_if_missing=True, the pareto frontier will be computed
            on-the-fly, which may be slow for large outcome spaces.
        """
        if not file.is_file():
            return self
        self.stats = ScenarioStats.from_dict(
            load(file),
            ufuns=self.ufuns if calc_pareto_if_missing else None,
            calc_pareto_if_missing=calc_pareto_if_missing,
        )
        return self

    def load_stats(self, folder: PathLike | str, calc_pareto_if_missing: bool = False):
        """Loads scenario statistics from a folder, searching for supported formats.

        Args:
            folder: Folder containing the stats file.
            calc_pareto_if_missing: If True and the loaded stats have no pareto frontier
                data, calculate it using this scenario's utility functions.

        Returns:
            Self for method chaining.

        Notes:
            Looks for stats in the following order (for backward compatibility):
            1. _stats.yaml (new format)
            2. stats.json (legacy format from cartesian_tournament < 0.14.0)

            Handles stats files that may have been saved without pareto frontier data
            (when include_pareto_frontier=False was used during saving).

            When calc_pareto_if_missing=True, the pareto frontier will be computed
            on-the-fly, which may be slow for large outcome spaces.
        """
        folder = Path(folder)
        # Try new format first (_stats.yaml), then legacy format (stats.json)
        for stats_file in (STATS_FILE_NAME, "_stats.yml", "stats.json"):
            path = folder / stats_file
            if path.is_file():
                self.stats = ScenarioStats.from_dict(
                    load(path),
                    ufuns=self.ufuns if calc_pareto_if_missing else None,
                    calc_pareto_if_missing=calc_pareto_if_missing,
                )
                break
        return self

    @staticmethod
    def from_genius_folder(
        path: PathLike | str,
        ignore_discount=False,
        ignore_reserved=False,
        safe_parsing=True,
        load_cached_inverse: bool = False,
    ) -> Scenario | None:
        """Loads a scenario from a folder containing Genius-format XML files.

        Args:
            path: Directory containing the domain and utility function XML files.
            ignore_discount: If True, ignore time-based discounting in utility functions.
            ignore_reserved: If True, set reserved values to -inf.
            safe_parsing: If True, apply more stringent validation during parsing.
            load_cached_inverse: If True, attach any saved ufun inverses found in
                ``<folder>/_inverses`` so `invert` is served from disk instead of
                recomputing. Default **False**: loading a cached inverse is always
                explicit, because reusing a stale one silently corrupts every
                negotiation that uses it. Even when True, the cache is fully
                re-validated before use.

        Returns:
            The loaded Scenario, or None if loading fails.
        """
        s = load_genius_domain_from_folder(
            folder_name=str(path),
            ignore_discount=ignore_discount,
            ignore_reserved=ignore_reserved,
            safe_parsing=safe_parsing,
        )
        if s is None:
            return s
        s.load_info(path)
        return s._maybe_attach_inverses(path, load_cached_inverse)

    @classmethod
    def load(
        cls,
        folder: Path | str,
        safe_parsing=False,
        ignore_discount=False,
        load_stats=True,
        load_info=True,
        load_cached_inverse: bool = False,
        safe_mode: bool | None = None,
        allowed_modules: tuple[str, ...] = SCENARIO_TYPE_MODULES,
        **kwargs,
    ) -> Scenario | None:
        """
        Loads the scenario from a folder with supported formats: XML, YML

        Args:
            folder: The folder to load from.
            safe_parsing: Apply stricter validation while parsing.
            ignore_discount: Ignore time-based discounting.
            load_stats: Load ``_stats.yaml`` if present.
            load_info: Load the info file if present.
            load_inverse: Attach any saved inverses found in ``<folder>/_inverses``
                so `invert` on the loaded ufuns is served from disk. Default True —
                loading is automatic, but only ever finds something when the
                scenario was explicitly saved with ``dumpas(..., save_inverse=True)``.
                The cache is still fully re-validated before use.
            safe_mode: If True, the YAML files are treated as untrusted: they may
                only name classes from ``allowed_modules`` and may not contain
                pickled objects other than those negmas itself writes
                (`UnsafeTypeError` otherwise). If False, anything is loaded (the
                old behaviour) - use it for files you wrote yourself, e.g.
                scenarios whose ufuns hold lambdas; a malicious file can then run
                code. If None (default), the ``NEGMAS_SAFE_MODE`` environment
                variable decides, and safe mode is on when it is not set.
            allowed_modules: Packages whose classes the YAML files may name in
                safe mode (default `SCENARIO_TYPE_MODULES`). Add your own
                package if your scenarios use its outcome spaces or ufuns.
                Only used for YAML scenarios.
        """
        for finder, loader in (
            (find_domain_and_utility_files_yaml, cls.from_yaml_folder),
            (find_domain_and_utility_files_xml, cls.from_genius_folder),
            (find_domain_and_utility_files_geniusweb, cls.from_geniusweb_folder),
        ):
            domain, _ = finder(folder)
            if domain is None:
                continue
            extra = (
                dict(safe_mode=safe_mode, allowed_modules=allowed_modules)
                if loader == cls.from_yaml_folder
                else dict()
            )
            s = loader(
                folder,
                safe_parsing=safe_parsing,
                ignore_discount=ignore_discount,
                **extra,
                **kwargs,
            )
            if s is not None and load_info:
                s.load_info(folder)
            if s is not None and load_stats:
                s.load_stats(folder)
            if s is not None and load_cached_inverse:
                s.attach_inverses(folder)
            return s

    @classmethod
    def is_loadable(cls, path: PathLike | str):
        """Checks whether a directory contains a valid loadable scenario."""
        if not Path(path).is_dir():
            return False
        for finder in (
            find_domain_and_utility_files_yaml,
            find_domain_and_utility_files_xml,
            find_domain_and_utility_files_geniusweb,
        ):
            d, _ = finder(Path(path))
            if d is not None:
                return True
        return False

    @staticmethod
    def from_genius_files(
        domain: PathLike,
        ufuns: Iterable[PathLike],
        info: PathLike | None = None,
        ignore_discount=False,
        ignore_reserved=False,
        safe_parsing=True,
        name: str | None = None,
        load_cached_inverse: bool = False,
    ) -> Scenario | None:
        """Loads a scenario from specific Genius-format XML file paths.

        Args:
            domain: Path to the domain XML file.
            ufuns: Paths to the utility function XML files.
            info: Optional path to the scenario info file.
            ignore_discount: If True, ignore time-based discounting.
            ignore_reserved: If True, set reserved values to -inf.
            safe_parsing: If True, apply more stringent validation during parsing.
            name: Optional name for the scenario. If None, uses domain file stem.
            load_cached_inverse: If True, attach any saved ufun inverses found in
                the folder's ``_inverses`` subfolder so `invert` is served from
                disk. Default **False**: loading a cached inverse is always
                explicit, because reusing a stale one silently corrupts every
                negotiation that uses it. Even when True, the cache is fully
                re-validated before use.

        Returns:
            The loaded Scenario, or None if loading fails.
        """
        s = load_genius_domain(
            domain,
            [_ for _ in ufuns],
            safe_parsing=safe_parsing,
            ignore_discount=ignore_discount,
            ignore_reserved=ignore_reserved,
            normalize_utilities=False,
            normalize_max_only=False,
            name=name,  # Pass through the name parameter
        )
        if not s:
            return s
        if info is not None:
            s.load_info_file(Path(info))
        return s._maybe_attach_inverses(Path(domain).parent, load_cached_inverse)

    @staticmethod
    def from_geniusweb_folder(
        path: PathLike | str,
        ignore_discount=False,
        ignore_reserved=False,
        use_reserved_outcome=False,
        safe_parsing=True,
        load_cached_inverse: bool = False,
    ) -> Scenario | None:
        """Loads a scenario from a folder containing GeniusWeb-format JSON files.

        Args:
            path: Directory containing the domain and utility function JSON files.
            ignore_discount: If True, ignore time-based discounting.
            ignore_reserved: If True, set reserved values to -inf.
            use_reserved_outcome: If True, use reserved outcome instead of reserved value.
            safe_parsing: If True, apply more stringent validation during parsing.

        Returns:
            The loaded Scenario, or None if loading fails.
        """
        s = load_geniusweb_domain_from_folder(
            folder_name=str(path),
            ignore_discount=ignore_discount,
            use_reserved_outcome=use_reserved_outcome,
            ignore_reserved=ignore_reserved,
            safe_parsing=safe_parsing,
        )
        if not s:
            return s
        s.load_info(path)
        return s._maybe_attach_inverses(path, load_cached_inverse)

    @staticmethod
    def from_geniusweb_files(
        domain: PathLike,
        ufuns: Iterable[PathLike],
        info: PathLike | None = None,
        ignore_discount=False,
        ignore_reserved=False,
        use_reserved_outcome=False,
        safe_parsing=True,
        name: str | None = None,
        load_cached_inverse: bool = False,
    ) -> Scenario | None:
        """Loads a scenario from specific GeniusWeb-format JSON file paths.

        Args:
            domain: Path to the domain JSON file.
            ufuns: Paths to the utility function JSON files.
            info: Optional path to the scenario info file.
            ignore_discount: If True, ignore time-based discounting.
            ignore_reserved: If True, set reserved values to -inf.
            use_reserved_outcome: If True, use reserved outcome instead of reserved value.
            safe_parsing: If True, apply more stringent validation during parsing.
            name: Optional name for the scenario. If None, uses domain file stem.

        Returns:
            The loaded Scenario, or None if loading fails.
        """
        s = load_geniusweb_domain(
            domain,
            [_ for _ in ufuns],
            safe_parsing=safe_parsing,
            ignore_discount=ignore_discount,
            ignore_reserved=ignore_reserved,
            use_reserved_outcome=use_reserved_outcome,
            normalize_utilities=False,
            normalize_max_only=False,
            name=name,  # Pass through the name parameter
        )
        if not s:
            return s
        if info is not None:
            s.load_info_file(Path(info))
        return s._maybe_attach_inverses(Path(domain).parent, load_cached_inverse)

    @classmethod
    def from_yaml_folder(
        cls,
        path: PathLike | str,
        ignore_discount=False,
        ignore_reserved=False,
        safe_parsing=True,
        load_cached_inverse: bool = False,
        safe_mode: bool | None = None,
        allowed_modules: tuple[str, ...] = SCENARIO_TYPE_MODULES,
    ) -> Scenario | None:
        """Loads a scenario from a folder containing YAML files.

        Args:
            path: Directory containing the domain and utility function YAML files.
            ignore_discount: If True, ignore time-based discounting.
            ignore_reserved: If True, set reserved values to -inf.
            safe_parsing: Unused; YAML parsing is always safe.
            safe_mode: If True, the YAML files are treated as untrusted: they may
                only name classes from ``allowed_modules`` and may not contain
                pickled objects other than those negmas itself writes
                (`UnsafeTypeError` otherwise). If False, anything is loaded (the
                old behaviour) - use it for files you wrote yourself, e.g.
                scenarios whose ufuns hold lambdas; a malicious file can then run
                code. If None (default), the ``NEGMAS_SAFE_MODE`` environment
                variable decides, and safe mode is on when it is not set.
            allowed_modules: Packages whose classes the YAML files may name in
                safe mode (default `SCENARIO_TYPE_MODULES`). Add your own
                package if your scenarios use its outcome spaces or ufuns.

        Returns:
            The loaded Scenario, or None if loading fails.
        """
        domain, ufuns = find_domain_and_utility_files_yaml(path)
        if not domain:
            return None
        s = cls.from_yaml_files(
            domain=domain,
            ufuns=ufuns,
            ignore_discount=ignore_discount,
            ignore_reserved=ignore_reserved,
            safe_parsing=safe_parsing,
            name=Path(path).name,  # Use folder name as scenario name
            safe_mode=safe_mode,
            allowed_modules=allowed_modules,
        )
        if not s:
            return s
        # Override source to be the folder path instead of individual files
        s = evolve(s, source=Path(path))
        s.load_info(path)
        return s._maybe_attach_inverses(path, load_cached_inverse)

    @classmethod
    def from_yaml_files(
        cls,
        domain: PathLike,
        ufuns: Iterable[PathLike],
        info: PathLike | None = None,
        ignore_discount=False,
        ignore_reserved=False,
        safe_parsing=True,
        python_class_identifier="type",
        name: str | None = None,
        load_cached_inverse: bool = False,
        safe_mode: bool | None = None,
        allowed_modules: tuple[str, ...] = SCENARIO_TYPE_MODULES,
    ) -> Scenario | None:
        """Loads a scenario from specific YAML file paths.

        Args:
            domain: Path to the domain YAML file.
            ufuns: Paths to the utility function YAML files.
            info: Optional path to the scenario info file.
            ignore_discount: If True, ignore time-based discounting.
            ignore_reserved: If True, set reserved values to -inf.
            safe_parsing: Unused; YAML parsing is always safe.
            python_class_identifier: Key used to identify the Python class type in YAML.
            name: Optional name for the scenario. If None, uses name from YAML or domain file stem.
            safe_mode: If True, the YAML files are treated as untrusted: they may
                only name classes from ``allowed_modules`` and may not contain
                pickled objects other than those negmas itself writes
                (`UnsafeTypeError` otherwise). If False, anything is loaded (the
                old behaviour) - use it for files you wrote yourself, e.g.
                scenarios whose ufuns hold lambdas; a malicious file can then run
                code. If None (default), the ``NEGMAS_SAFE_MODE`` environment
                variable decides, and safe mode is on when it is not set.
            allowed_modules: Packages whose classes the YAML files may name in
                safe mode (default `SCENARIO_TYPE_MODULES`). Add your own
                package if your scenarios use its outcome spaces or ufuns.

        Returns:
            The loaded Scenario, or None if loading fails.
        """
        _ = safe_parsing  # yaml parsing is always safe
        if safe_mode is None:
            safe_mode = safe_mode_from_env(True)
        with restrict_types(allowed_modules if safe_mode else None):
            return cls._from_yaml_files(
                domain=domain,
                ufuns=ufuns,
                info=info,
                ignore_discount=ignore_discount,
                ignore_reserved=ignore_reserved,
                python_class_identifier=python_class_identifier,
                name=name,
                load_cached_inverse=load_cached_inverse,
            )

    @classmethod
    def _from_yaml_files(
        cls,
        domain: PathLike,
        ufuns: Iterable[PathLike],
        info: PathLike | None,
        ignore_discount: bool,
        ignore_reserved: bool,
        python_class_identifier: str,
        name: str | None,
        load_cached_inverse: bool,
    ) -> Scenario | None:
        def adjust_type(d: dict, base: str = "negmas", domain=None) -> dict:
            """Ensures type fields have full module paths and sets outcome space."""
            if "." not in d["type"]:
                d["type"] = f"{base}.{d['type']}"
            if domain is not None:
                d["outcome_space"] = domain
            return d

        domain_dict = adjust_type(load(domain))
        domain_dict["path"] = Path(domain)
        # If outcome space has no name in YAML, use domain file stem
        if "name" not in domain_dict or not domain_dict["name"]:
            domain_dict["name"] = Path(domain).stem

        os = deserialize(
            domain_dict,
            base_module="negmas",
            python_class_identifier=python_class_identifier,
        )
        utils = [
            deserialize(
                adjust_type(load(fname), domain=os) | {"path": path},
                python_class_identifier=python_class_identifier,
                base_module="negmas",
            )
            for fname, path in zip(ufuns, ufuns)
        ]

        # d = load(domain)
        # type_ = d.pop("type", "")
        # assert (
        #     "OutcomeSpace" in type_
        # ), f"Unknown type or no type for domain file: {domain=}\n{d=}"
        # type_ = f"negmas.outcomes.{type_}"
        # d["issues"]
        # os = instantiate(type_, **d)
        # utils = []
        # for fname in ufuns:
        #     d = load(fname)
        #     type_ = d.pop("type", "")
        #     assert (
        #         "Fun" in type_
        #     ), f"Unknown type or no type for ufun file: {domain=}\n{d=}"
        #     type_ = f"negmas.preferences.{type_}"
        #     utils.append(instantiate(type_, **d))
        assert isinstance(os, CartesianOutcomeSpace)

        # Determine scenario name: use provided name, or fallback to domain file stem
        scenario_name = name if name is not None else Path(domain).stem

        # Build source: tuple of (domain_path, ufun_path1, ufun_path2, ...)
        source_paths = (Path(domain),) + tuple(Path(u) for u in ufuns)

        s = Scenario(
            outcome_space=os,
            ufuns=tuple(utils),
            name=scenario_name,
            source=source_paths,
        )  # type: ignore
        if s and ignore_discount:
            s = s.remove_discounting()
        if s and ignore_reserved:
            s = s.remove_reserved_values()
        if info is not None:
            s.load_info_file(Path(info))
        return s._maybe_attach_inverses(Path(domain).parent, load_cached_inverse)


def get_domain_issues(
    domain_file_name: PathLike | str,
    n_discretization: int | None = None,
    safe_parsing=False,
) -> Sequence[Issue] | None:
    """
    Returns the issues of a given XML domain (Genius Format)

    Args:
        domain_file_name: Name of the file
        n_discretization: Number of discrete levels per continuous variable.
        max_cardinality: Maximum number of outcomes in the outcome space after discretization. Used only if `n_discretization` is given.
        safe_parsing: Apply more checks while parsing

    Returns:
        List of issues

    """
    issues = None
    if domain_file_name is not None:
        issues, _ = issues_from_genius(
            domain_file_name,
            safe_parsing=safe_parsing,
            n_discretization=n_discretization,
        )
    return issues


def load_genius_domain(
    domain_file_name: PathLike,
    utility_file_names: Iterable[PathLike] | None = None,
    ignore_discount=False,
    ignore_reserved=False,
    safe_parsing=True,
    name: str | None = None,
    **kwargs,
) -> Scenario:
    """
    Loads a genius domain, creates appropriate negotiators if necessary

    Args:
        domain_file_name: XML file containing Genius-formatted domain spec
        utility_file_names: XML files containing Genius-fromatted ufun spec
        ignore_reserved: Sets the reserved_value of all ufuns to -inf
        ignore_discount: Ignores discounting
        safe_parsing: Applies more stringent checks during parsing
        name: Optional name for the scenario. If None, uses domain file stem.

    Returns:
        A `Domain` ready to run

    """

    issues = None
    if domain_file_name is not None:
        issues, _ = issues_from_genius(domain_file_name, safe_parsing=safe_parsing)

    agent_info = []
    if utility_file_names is None:
        utility_file_names = []
    for ufname in utility_file_names:
        try:
            utility, discount_factor = UtilityFunction.from_genius(
                file_name=ufname,
                issues=issues,
                safe_parsing=safe_parsing,
                ignore_discount=ignore_discount,
                ignore_reserved=ignore_reserved,
                name=Path(ufname).stem,
            )
        except Exception as e:
            raise OSError(
                f"Ufun named {Path(ufname).name} cannot be read: {e.__class__.__name__}({e})"
            )

        agent_info.append(
            {
                "ufun": utility,
                "ufun_name": Path(ufname).stem,
                "ufun_file_name": ufname,
                "reserved_value_func": utility.reserved_value
                if utility is not None
                else float("-inf"),
                "discount_factor": discount_factor,
            }
        )
    if domain_file_name is not None:
        kwargs["dynamic_entry"] = False
        kwargs["max_n_agents"] = None
        if not ignore_discount:
            for info in agent_info:
                info["ufun"] = (
                    info["ufun"]
                    if info["discount_factor"] is None or info["discount_factor"] == 1.0
                    else make_discounted_ufun(
                        ufun=info["ufun"],
                        discount_per_round=info["discount_factor"],
                        power_per_round=1.0,
                    )
                )
    if issues is None:
        raise ValueError(f"Could not load domain {domain_file_name}")

    # Use provided name, or fallback to domain file stem
    scenario_name = name if name is not None else Path(domain_file_name).stem

    # Build source: tuple of (domain_path, ufun_path1, ufun_path2, ...)
    source_paths = (Path(domain_file_name),) + tuple(
        Path(_["ufun_file_name"]) for _ in agent_info
    )

    return Scenario(
        outcome_space=make_os(
            issues, name=Path(domain_file_name).stem, path=Path(domain_file_name)
        ),
        ufuns=tuple(_["ufun"] for _ in agent_info),
        name=scenario_name,
        source=source_paths,
    )


def load_genius_domain_from_folder(
    folder_name: str | PathLike,
    ignore_reserved=False,
    ignore_discount=False,
    safe_parsing=False,
    **kwargs,
) -> Scenario:
    """
    Loads a genius domain from a folder. See ``load_genius_domain`` for more details.

    Args:
        folder_name: A folder containing one XML domain file and one or more ufun files in Genius format
        ignore_reserved: Sets the reserved_value of all ufuns to -inf
        ignore_discount: Ignores discounting
        safe_parsing: Applies more stringent checks during parsing
        kwargs: Extra arguments to pass verbatim to SAOMechanism constructor

    Returns:
        A domain ready for `make_session`

    Examples:

        >>> from pathlib import Path
        >>> import negmas
        >>> from negmas import load_genius_domain_from_folder

        Try loading and running a domain with predetermined agents:
        >>> domain = load_genius_domain_from_folder(
        ...     Path(negmas.__file__).parent.parent.parent / "tests/data/Laptop"
        ... )


        Try loading a domain and check the resulting ufuns
        >>> domain = load_genius_domain_from_folder(
        ...     Path(negmas.__file__).parent.parent.parent / "tests/data/Laptop"
        ... )

        >>> domain.n_issues, domain.n_negotiators
        (3, 2)

        >>> [type(_) for _ in domain.ufuns]
        [<class 'negmas.preferences.crisp.linear.LinearAdditiveUtilityFunction'>, <class 'negmas.preferences.crisp.linear.LinearAdditiveUtilityFunction'>]

        Try loading a domain forcing a single issue space
        >>> domain = load_genius_domain_from_folder(
        ...     Path(negmas.__file__).parent.parent.parent / "tests/data/Laptop"
        ... ).to_single_issue()
        >>> domain.n_issues, domain.n_negotiators
        (1, 2)
        >>> [type(_) for _ in domain.ufuns]
        [<class 'negmas.preferences.crisp.linear.LinearAdditiveUtilityFunction'>, <class 'negmas.preferences.crisp.linear.LinearAdditiveUtilityFunction'>]


        Try loading a domain with nonlinear ufuns:
        >>> folder_name = (
        ...     Path(negmas.__file__).parent.parent.parent / "tests/data/10issues"
        ... )
        >>> domain = load_genius_domain_from_folder(folder_name)
        >>> print(domain.n_issues)
        10
        >>> print(domain.n_negotiators)
        2
        >>> print([type(u) for u in domain.ufuns])
        [<class 'negmas.preferences.crisp.nonlinear.HyperRectangleUtilityFunction'>, <class 'negmas.preferences.crisp.nonlinear.HyperRectangleUtilityFunction'>]
        >>> u = domain.ufuns[0]
        >>> print(u.outcome_ranges[0])
        {1: (7.0, 9.0), 3: (2.0, 7.0), 5: (0.0, 8.0), 8: (0.0, 7.0)}

        >>> print(u.mappings[0])
        97.0
        >>> print(u([0.0] * domain.n_issues))
        0
        >>> print(u([0.5] * domain.n_issues))
        186.0
    """
    folder_name = str(folder_name)
    folder_path = Path(folder_name)
    files = sorted(listdir(folder_name))
    domain_file_name = None
    utility_file_names = []
    for f in files:
        if not f.endswith(".xml") or f.endswith("pareto.xml"):
            continue
        full_name = folder_name + "/" + f
        root = ET.parse(full_name).getroot()

        if root.tag == "negotiation_template":
            domain_file_name = Path(full_name)
        elif root.tag == "utility_space":
            utility_file_names.append(full_name)
    if domain_file_name is None:
        raise ValueError("Cannot find a domain file")
    s = load_genius_domain(
        domain_file_name=domain_file_name,
        utility_file_names=utility_file_names,
        safe_parsing=safe_parsing,
        ignore_reserved=ignore_reserved,
        ignore_discount=ignore_discount,
        name=folder_path.name,  # Use folder name as scenario name
        **kwargs,
    )
    # Override source to be the folder path instead of individual files
    return evolve(s, source=folder_path)


def find_domain_and_utility_files_yaml(
    folder_name,
) -> tuple[PathLike | None, list[PathLike]]:
    """Finds the domain and utility_function files in a folder"""
    files = sorted(listdir(folder_name))
    domain_file_name = None
    utility_file_names = []
    folder_name = str(folder_name)
    for f in files:
        # Skip hidden / OS sidecar files, notably macOS AppleDouble
        # resource forks (._Foo.yml) that ride along in archives created
        # or transferred on a Mac. They end in .yml but are binary, so
        # yaml.safe_load chokes on them with a UnicodeDecodeError before
        # any real scenario is loaded.
        if f.startswith("."):
            continue
        if not f.endswith(".yml") and not f.endswith(".yaml"):
            continue
        full_name = folder_name + "/" + f
        data = load(full_name)
        if data and "OutcomeSpace" in data.get("type", ""):
            domain_file_name = full_name
        elif data and ("fun" in data.get("type", "").lower()):
            utility_file_names.append(full_name)
    return domain_file_name, utility_file_names


def find_domain_and_utility_files_geniusweb(
    folder_name,
) -> tuple[PathLike | None, list[PathLike]]:
    """Finds the domain and utility_function files in a folder"""
    files = sorted(listdir(folder_name))
    domain_file_name = None
    utility_file_names = []
    folder_name = str(folder_name)
    for f in files:
        if not f.endswith(".json") or f.endswith("specials.json"):
            continue
        full_name = folder_name + "/" + f
        data = load(full_name)

        if data and "issuesValues" in data.keys():
            domain_file_name = full_name
        elif data and "LinearAdditiveUtilitySpace" in data.keys():
            utility_file_names.append(full_name)
    return domain_file_name, utility_file_names


def find_domain_and_utility_files_xml(
    folder_name,
) -> tuple[PathLike | None, list[PathLike]]:
    """Finds the domain and utility_function files in a folder"""
    files = sorted(listdir(folder_name))
    domain_file_name = None
    utility_file_names = []
    folder_name = str(folder_name)
    for f in files:
        if not f.endswith(".xml") or f.endswith("pareto.xml"):
            continue
        full_name = folder_name + "/" + f
        root = ET.parse(full_name).getroot()

        if root.tag == "negotiation_template":
            domain_file_name = full_name
        elif root.tag == "utility_space":
            utility_file_names.append(full_name)
    return domain_file_name, utility_file_names  #


def load_geniusweb_domain_from_folder(
    folder_name: str | PathLike,
    ignore_reserved=False,
    ignore_discount=False,
    use_reserved_outcome=False,
    safe_parsing=False,
    **kwargs,
) -> Scenario:
    """
    Loads a genius-web domain from a folder. See ``load_geniusweb_domain`` for more details.

    Args:
        folder_name: A folder containing one XML domain file and one or more ufun files in Genius format
        ignore_reserved: Sets the reserved_value of all ufuns to -inf
        ignore_discount: Ignores discounting
        safe_parsing: Applies more stringent checks during parsing
        kwargs: Extra arguments to pass verbatim to SAOMechanism constructor

    Returns:
        A domain ready for `make_session`

    """
    folder_name = str(folder_name)
    folder_path = Path(folder_name)
    domain_file_name, utility_file_names = find_geniusweb_domain_and_utility_files(
        folder_name
    )

    if domain_file_name is None:
        raise ValueError("Cannot find a domain file")
    s = load_geniusweb_domain(
        domain_file_name=domain_file_name,
        utility_file_names=utility_file_names,
        safe_parsing=safe_parsing,
        ignore_reserved=ignore_reserved,
        ignore_discount=ignore_discount,
        use_reserved_outcome=use_reserved_outcome,
        name=folder_path.name,  # Use folder name as scenario name
        **kwargs,
    )
    # Override source to be the folder path instead of individual files
    return evolve(s, source=folder_path)


def find_geniusweb_domain_and_utility_files(
    folder_name,
) -> tuple[PathLike | None, list[PathLike]]:
    """Finds the domain and utility_function files in a GeniusWeb formatted json folder"""
    files = sorted(listdir(folder_name))
    domain_file_name = None
    utility_file_names = []
    folder_name = str(folder_name)
    for f in files:
        if not f.endswith(".json"):
            continue
        full_name = folder_name + "/" + f
        d = load(full_name)
        if any(_ in d.keys() for _ in GENIUSWEB_UFUN_TYPES):
            utility_file_names.append(full_name)
        elif "issuesValues" in d.keys():
            domain_file_name = full_name
    return domain_file_name, utility_file_names


def find_genius_domain_and_utility_files(
    folder_name,
) -> tuple[PathLike | None, list[PathLike]]:
    """Finds the domain and utility_function files in a folder"""
    files = sorted(listdir(folder_name))
    domain_file_name = None
    utility_file_names = []
    folder_name = str(folder_name)
    for f in files:
        if not f.endswith(".xml") or f.endswith("pareto.xml"):
            continue
        full_name = folder_name + "/" + f
        root = ET.parse(full_name).getroot()

        if root.tag == "negotiation_template":
            domain_file_name = full_name
        elif root.tag == "utility_space":
            utility_file_names.append(full_name)
    return domain_file_name, utility_file_names  #


def load_geniusweb_domain(
    domain_file_name: PathLike,
    utility_file_names: Iterable[PathLike] | None = None,
    ignore_discount=False,
    ignore_reserved=False,
    use_reserved_outcome=False,
    safe_parsing=True,
    name: str | None = None,
    **kwargs,
) -> Scenario:
    """
    Loads a geniusweb domain, creates appropriate negotiators if necessary

    Args:
        domain_file_name: JSON file containing GeniusWeb-formatted domain spec
        utility_file_names: JSON files containing GeniusWeb-fromatted ufun spec
        ignore_reserved: Sets the reserved_value of all ufuns to -inf
        ignore_discount: Ignores discounting
        use_reserved_outcome: If True, use reserved outcome instead of reserved value
        safe_parsing: Applies more stringent checks during parsing
        name: Optional name for the scenario. If None, uses name from JSON or domain file stem.
        kwargs: Extra arguments to pass verbatim to SAOMechanism constructor

    Returns:
        A `Domain` ready to run

    """

    issues = None
    # Read the domain file to get the embedded name (if any) for the outcome space
    domain_data = load(domain_file_name)
    os_name_from_file = domain_data.get("name", None)

    if domain_file_name is not None:
        issues, _ = issues_from_geniusweb(domain_file_name, safe_parsing=safe_parsing)

    agent_info = []
    if utility_file_names is None:
        utility_file_names = []
    for ufname in utility_file_names:
        utility, discount_factor = UtilityFunction.from_geniusweb(
            file_name=ufname,
            issues=issues,
            safe_parsing=safe_parsing,
            ignore_discount=ignore_discount,
            ignore_reserved=ignore_reserved,
            use_reserved_outcome=use_reserved_outcome,
            name=Path(ufname).stem,
        )
        agent_info.append(
            {
                "ufun": utility,
                "ufun_name": Path(ufname).stem,
                "ufun_file_name": ufname,
                "reserved_value_func": utility.reserved_value
                if utility is not None
                else float("-inf"),
                "discount_factor": discount_factor,
            }
        )
    if domain_file_name is not None:
        kwargs["dynamic_entry"] = False
        kwargs["max_n_agents"] = None
        if not ignore_discount:
            for info in agent_info:
                info["ufun"] = (
                    info["ufun"]
                    if info["discount_factor"] is None or info["discount_factor"] == 1.0
                    else make_discounted_ufun(
                        ufun=info["ufun"],
                        discount_per_round=info["discount_factor"],
                        power_per_round=1.0,
                    )
                )
    if issues is None:
        raise ValueError(f"Could not load domain {domain_file_name}")

    # Determine outcome space name: use name from file if present, otherwise use file stem
    os_name = os_name_from_file if os_name_from_file else Path(domain_file_name).stem

    # Determine scenario name: use provided name, or fallback to domain file stem
    scenario_name = name if name is not None else Path(domain_file_name).stem

    # Build source: tuple of (domain_path, ufun_path1, ufun_path2, ...)
    source_paths = (Path(domain_file_name),) + tuple(
        Path(_["ufun_file_name"]) for _ in agent_info
    )

    return Scenario(
        outcome_space=make_os(issues, name=os_name, path=Path(domain_file_name)),
        ufuns=[_["ufun"] for _ in agent_info],  # type: ignore We trust that the ufun will be loaded
        name=scenario_name,
        source=source_paths,
    )
