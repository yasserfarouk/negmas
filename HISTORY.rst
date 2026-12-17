History
=======

Release 0.19.1
--------------

**Fixed:**

* [st] (reported by Pieter Jooste, with the two fixes below)
  ``HillClimbingSTMechanism`` explores the correct neighbors of integer range
  issues. It could only jump to the minimum value; it now moves one step up or
  down (respecting ``step``). Optional issues no longer raise an error.
* [st] ``HillClimbingSTMechanism`` no longer returns a nested agreement
  (``((3, 3),)``) when it runs out of neighbors at an outcome that some negotiator
  rejects. The negotiation now ends as broken with no agreement.
* [st] ``HillClimbingSTMechanism`` picks the next neighbor uniformly. The last one
  was twice as likely as any other.

**Dependencies:**

* [deps] ``uv.lock`` moves to patched releases of filelock, mistune, pillow,
  soupsieve and tornado (40 Dependabot alerts). The lockfile now covers Python
  3.11.5 and later only, as the patched releases need it. This affects development
  and CI, not the Python versions negmas can be installed on.

Release 0.19.0
--------------

**Security:**

* [inout, serialization] Loading a scenario can no longer run code from its
  files (#122, reported by Dilanka Kaushal Hewage, r3vpwnx). ``Scenario.load``,
  ``Scenario.from_yaml_folder`` and ``Scenario.from_yaml_files`` take
  ``safe_mode`` (default: the ``NEGMAS_SAFE_MODE`` environment variable, on when
  it is not set). In safe mode a ``type`` may only name a class from
  ``negmas.outcomes``, ``negmas.preferences`` or ``negmas.helpers.prob``
  (``SCENARIO_TYPE_MODULES``; extend with ``allowed_modules=``), and pickled
  values may only rebuild the functions negmas itself pickles for random linear
  ufuns (``SAFE_PICKLE_GLOBALS``); anything else raises ``UnsafeTypeError``.
  ``safe_mode=False`` (or ``NEGMAS_SAFE_MODE=0``) gives the old behaviour, e.g.
  for your own scenarios whose ufuns hold lambdas. ``deserialize`` gains the
  same ``safe_mode``/``allowed_modules`` arguments but stays unrestricted by
  default (``NEGMAS_SAFE_MODE=1`` turns it on), and ``restrict_types`` applies
  the restriction to a ``with`` block.

**Fixed:**

* [negotiators] ``Controller.create_negotiator``/``make_negotiator`` no longer
  write the arguments of one call into the controller's default negotiator
  parameters. After one ``create_negotiator(id=X, ...)`` every later negotiator
  reused ``X`` and replaced the previous one in the controller.
* [situated] Contracts are signed, reported to agents (``on_contracts_finalized``)
  and logged in the same order in every process. They were kept in plain sets,
  so their order changed with ``PYTHONHASHSEED`` even in a seeded world; they now
  use the new insertion-ordered ``InsertionOrderedSet``
  (``negmas.helpers.types``).
* [preferences, inout] Scenarios that could not be saved or loaded back:
  ``ComplexNonlinearUtilityFunction.to_dict`` dropped its type, reserved value,
  name and outcome space (saving such a scenario failed); mappings keyed by
  outcomes (``MappingUtilityFunction``, ``ProbMappingUtilityFunction``,
  ``TableMultiFun``) were written with tuple keys that YAML/JSON cannot read
  back (now stored as ``mapping_items`` pairs; the old form still loads);
  ``ScipyDistribution`` was saved without its parameters; and saved scenarios
  shortened every negmas type to its bare name even when ``negmas`` does not
  export it (e.g. ``ScipyDistribution``).
* [preferences] ``LinearUtilityFunction``/``AffineUtilityFunction`` (and the
  function in ``NonLinearAggregationUtilityFunction``) ignored a custom
  ``python_class_identifier`` for nested values, so serializing them with, e.g.,
  ``python_class_identifier="type"`` produced data that could not be loaded.
* [preferences] Random GLA/GPA ufuns with large non-numeric factors used
  ``hash()`` in a lambda, so their utilities changed in every Python process
  (string hashing is randomized) and could not be saved as data. They now use
  the new serializable ``ValueHashMultiFun`` (same values for numbers, a stable
  CRC32 for other values). Random ``ComplexNonlinearUtilityFunction``\ s use the
  new ``WeightedSum`` instead of a lambda (same values).
* [sao, gb] An offer given as a list (instead of a tuple) no longer crashes the
  mechanism with ``TypeError: unhashable type: 'list'`` now that offers are kept
  in sets. SAO and GB mechanisms turn a list outcome in a negotiator's response
  (including a re-asked offer or an action passed to ``step``) into a tuple.

Release 0.18.0
--------------

**New:**

* [mechanisms] Action constraints: rules every action must satisfy, given as
  ``action_constraints=`` or added/removed at any time
  (``add_action_constraint``/``remove_action_constraint``). A violating action
  is reported to the negotiator (new callback ``on_action_refused``), asked
  again up to ``action_constraint_retries`` times, then either raises
  ``ActionConstraintViolation`` (handled like an exception raised by the
  negotiator) or is replaced by the protocol's null action
  (``on_action_constraint_violation="raise"|"none"``, overridable per
  constraint). Generic layer in ``negmas.action_constraints``; NMIs expose
  ``action_constraints`` and ``is_valid_action``.
* [sao, gb] Offer constraints (``negmas.offer_constraints``) for mechanisms with
  offers: ``NoRepeatedSelfOffers``, ``NoRepeatedOldSelfOffers``,
  ``NoRepeatedSelfRejectedOffers``, ``NoRepeatedOldSelfRejectedOffers``, the
  same four for the other negotiators' offers (``NoRepeated[Old]Other[Rejected]Offers``)
  and for everyone's (``NoRepeated[Old]All[Rejected]Offers``),
  ``NoOfferingJustRejectedOutcome``, ``RepeatLastOfferOnly`` and
  ``RepeatFinalOfferOnly``. The repetition rules share
  ``NoRepeatedOffersConstraint`` and ``offered_before(offer, negotiator_id, by=,
  old=, rejected=)`` on the mechanism. Checks never scan the history: SAO and GB
  keep an incremental per-negotiator ``OfferRecord`` and a per-outcome index. ``is_valid_offer`` on mechanisms, NMIs and
  negotiators.
* [gb] ``ConstrainedNegotiatorAdapter`` makes any SAO negotiator respect its
  mechanism's offer constraints by replacing refused offers with the nearest
  allowed outcome. ``NearestOutcomeSelector`` (shared with
  ``TAUNegotiatorAdapter``) measures "nearest" in utility, in the outcome
  space, or any weighted mix (``utility_weight``, ``outcome_weight``), and
  samples large outcome spaces instead of enumerating them.
* [helpers] ``force_single_thread``/``single_thread`` take
  ``check_time_limits`` (default ``False``) and ``margin``. With checks on,
  negotiator calls still run in the caller's thread (no per-call thread hop), but
  time limits are enforced. A call that ends late times out as in threaded mode.
  A call still running after ``margin`` times its limit is interrupted by a
  watchdog thread and raises ``TimeLimitExceeded`` (a ``TimeoutError``), which
  holds the traceback of where it was stuck. ``SAOMechanism`` treats it as a
  timeout and records the report in its exceptions, so worlds list it in
  ``negotiator_exceptions``. The mode can be switched on without code using
  ``NEGMAS_SINGLE_THREAD=1|check`` and ``NEGMAS_TIME_LIMIT_MARGIN``.
* [situated] ``World(save_details_at_end=...)`` (or
  ``NEGMAS_SAVE_DETAILS_AT_END=1``) writes the detail tables (simsteps, negs,
  actions) once when the simulation ends, instead of rewriting them after every
  step. They are written from the new ``World.on_simulation_end()`` hook. The
  hook runs once: after the last step, when ``step()`` finds the simulation over,
  and when ``run()`` returns or is ended by an exception. ``World.save_details()``
  writes the tables at any time; it falls back to csv if the storage format fails
  and never raises.

**Performance:**

* [common, mechanisms] Faster state copies (``state_for``, ``state4history``,
  ``MechanismState.asdict``) for plain attrs states. The history copy at the
  start of a step is skipped when it cannot be observed.
* [negotiators] Faster attribute access on ``ControlledNegotiator``.
* [situated] Negotiation records with already-flat annotations skip
  ``to_flat_dict``.

**Changed:**

* [sao] ``allow_offering_just_rejected_outcome=False`` is now implemented as a
  ``NoOfferingJustRejectedOutcome(on_violation="none")`` constraint (same
  behaviour).
* [gb] Per-thread offering constraints are now offer constraints:
  ``UniqueOffers`` is ``NoRepeatedSelfOffers``, ``LocalOfferingConstraint`` is
  ``OfferConstraint``, and ``RepeatLastOfferOnly``/``RepeatFinalOfferOnly``
  moved to ``negmas.offer_constraints`` (old import paths still work).
  ``GBMechanism(local_constraint_type=...)`` adds the constraint with
  ``on_violation="none"`` (the old behaviour). Custom local constraints written
  against the old ``(thread_state, history)`` signature must be ported to
  ``check(offer, negotiator_id, mechanism)``.
* [gb] ``TAUNegotiatorAdapter`` and the new adapter share a
  ``NegotiatorAdapter`` base; ``UtilityAdapter`` uses ``NearestOutcomeSelector``
  (``worse_switching_threshold`` is ignored).

* [outcomes] A constraint may provide ``repair(outcome)`` returning an outcome
  that satisfies it (or ``None``). ``CartesianOutcomeSpace.repair()`` applies
  the hooks of the violated constraints, and ``random_outcome()``, ``sample()``
  and the search inverter's mutations use it, so equality constraints (a fixed
  total) can be sampled. ``sample()`` on a constrained space keeps drawing (up
  to 10x the request) and returns what it found instead of failing.
* [outcomes] ``CartesianOutcomeSpace.to_dict``/``from_dict`` keep the
  constraints that can be serialized (instances of module-level classes);
  lambdas and closures are skipped with a warning. ``make_os`` takes
  ``constraints=``.

**Bug Fixes:**

* [gb] GB mechanisms ignored ``ignore_negotiator_exceptions`` (it was
  overwritten with ``enforce_issue_types`` and never passed on) and did not
  handle negotiator exceptions at all; they now end the negotiation with an
  error like SAO does. ``end_on_no_response`` was overwritten the same way.
* [gb] ``RepeatLastOfferOnly`` could not be instantiated, ``AllOfferingConstraints``
  misspelled its field and ``~constraint`` did not work (``__not__`` instead of
  ``__invert__``).
* [gb] ``TAUNegotiatorAdapter.on_negotiation_end`` called the base negotiator's
  ``on_negotiation_start``.
* [gb] ``SerialTAUMechanism`` (and any GB mechanism with a global evaluator)
  crashed on its first step: the evaluator was called without
  ``active_thread``.
* [gb] ``GBMechanism`` (and so ``SerialTAUMechanism``, ``ParallelGBMechanism``
  and ``SerialGBMechanism``) created two threads per negotiator and listed every
  responder twice, so each negotiator proposed twice per step. With TAU's
  filtering rule the second (identical) proposal counted as a repetition and
  froze the negotiator on its first offer.
* [gb] ``check_offers``, ``enforce_issue_types`` and ``cast_offers`` were
  stored but never applied; GB now checks (and casts) offers as SAO does.
* [gb] The GB ``UtilBasedNegotiator`` family (e.g. GB ``AspirationNegotiator``)
  crashed when responding: it read ``state.current_offer``, which GB states do
  not have.
* [mechanisms] ``repr()``/``str()`` of a mechanism recursed forever (it printed
  the whole ``__dict__``, which refers back to the mechanism); it is now a
  one-line summary, and NMIs no longer print their mechanism.
* [sao, gb] A mechanism could not be recreated from its ``params``: the
  ``extra_callbacks`` setting was stored as ``enable_callbacks``.
* [tests] ``tests/core/test_tau.py`` was entirely commented out; it runs again.
* [docs] The first two tutorials (running a simple negotiation, integrating
  with Genius) had been deleted from the docs by accident; they are back.
* [outcomes] ``generalized_minkowski_distance`` counted matching (instead of
  differing) categorical values as distance 1.
* [outcomes] ``CartesianOutcomeSpace.is_valid`` (and ``in``, and so the SAO
  offer check) ignored the space's constraints.
* [preferences] Searching a constrained space for extreme outcomes crashed
  when rejection sampling found no valid outcome, which crashed time-based
  negotiators.
* [preferences] Linear/affine/GLA ``extreme_outcomes`` and the adaptive
  inverter's BIDS choice ignored the outcome space's constraints; they now use
  the generic (search) path on a constrained space.
* [outcomes] ``CartesianOutcomeSpace.from_dict`` failed with a ``TypeError``.
* [preferences] On a large constrained space, extreme outcomes enumerated the
  whole space and the adaptive inverter picked presorting (which cannot
  discretize it); such spaces are now searched (``needs_search``).
* [preferences] ``AdaptiveInverseUtilityFunction`` presorted (and so
  enumerated) every non-additive ufun whatever the space's size. Above
  ``max_presorting_outcomes`` it now uses ``SearchInverseUtilityFunction``.
  ``extreme_outcomes`` searches any finite space larger than 1,000,000 outcomes
  instead of enumerating it.
* [preferences] An outcome with a ``-inf`` utility (infeasible, or violating a
  ufun constraint) became the worst outcome, so ``minmax()`` returned ``-inf``
  and normalization and inverters produced ``nan``/``inf``. Extreme outcomes now
  skip non-finite utilities, and presorting puts such outcomes after its sorted
  part, so no utility query returns them.
* [outcomes] Sampling issues without replacement returned fewer outcomes than
  asked (e.g. about 50 of 100) because duplicates were dropped instead of
  replaced. Asking for at least every outcome of the space now returns all of
  them, shuffled, at once.
* [outcomes] Copying an issue (``copy``/``deepcopy``, including the deep copy of
  each ufun before a negotiation) lost any attribute set on it after
  construction.
* [models] ``PeekingDiscreteAcceptanceModel`` (also used by
  ``UncertainOpponentModel(accesses_real_acceptance=True)``) called
  ``respond_(state=..., offer=...)``, which raised ``TypeError`` because
  ``respond_`` no longer takes an ``offer`` argument. It now probes each
  opponent with a copy of the state whose ``current_offer`` is the outcome.

**Changes:**

* [scenarios] The bundled ``CameraB`` scenario now also ships its domain and
  profiles as YAML, along with precomputed ``_stats.yaml``, next to the
  original Genius XML files.
* [docs] Updated ecosystem figure.
* [deps] Lockfile refreshed (dependabot alerts).

Release 0.17.0
--------------

**New:**

* [outcomes] ``ListIssue`` and ``RecordIssue``. One issue holds a
  variable-length list of elements, ordered or unordered, with ``min_count``,
  ``max_count`` and ``unique_by``. The issue supports sampling, ``mutate``,
  ``to_discrete`` and serialization.
* [outcomes] ``IntIssue`` and ``RealIssue`` (factories over the infinite
  issues), and the new ``StrIssue``.
* [preferences] ``RecordAdditiveFun``, ``ListAggregationFun``,
  ``ListAggregationMultiFun`` and ``lift_element_ufun`` score lists. Extremes
  are found greedily and exactly; an unbounded sum raises
  ``UnboundedListUtilityError``.
* [preferences] ``SearchInverseUtilityFunction``. Inverters and Pareto
  samplers search list, string and infinite-integer issues instead of
  enumerating them, so the time-based negotiators work on them.
* [helpers] Per-component seeding. Every Pareto sampler,
  ``SamplingInverseUtilityFunction`` and ``NiceTitForTatNegotiator``
  (``sampler_seed``) take a ``seed``; ``with seeded(s):`` does the same for any
  block of code. Both run on a private ``RandomStream`` and leave the global
  generators untouched. The default (``None``) changes nothing.
* [preferences, outcomes] ``seed=`` on every random ufun generator (all
  ``.random()`` classmethods, ``UtilityFunction.generate_random``,
  ``generate_bilateral`` and ``generate_random_bilateral``, the functions in
  ``preferences.generators``, ``IPUtilityFunction.sample``, distributions'
  ``sample``) and on outcome-space sampling (``sample``, ``random_outcome``,
  ``enumerate_or_sample``). The same seed gives the same result; the default
  (``None``) draws from the global generators as before. Built on the new
  ``seedable`` decorator.
* [helpers] Ids of named objects, mechanisms, contracts, breaches and
  negotiation requests are reproducible once a global seed is set
  (``negmas.helpers.rand.uuid4``), from a stream that never shifts other draws.

**Changes:**

* [outcomes] ``DiscreteOutcomeSpace`` and ``DiscreteCartesianOutcomeSpace``
  are renamed ``EnumerableOutcomeSpace`` and
  ``EnumerableCartesianOutcomeSpace``: they hold finite, listable spaces,
  while ``is_discrete()`` now allows infinite ones. The old names still work
  but warn (``NegmasDeprecationWarning``). Saving writes the new name, so
  files saved by this version need it to load; files with the old name
  still load, with a warning. Projects should require ``negmas>=0.17``
  before switching to the new names or saving files with them.
* [outcomes] ``is_discrete()`` now means countable (possibly infinite),
  ``is_finite()`` means finitely many values, and the new ``is_enumerable()``
  means all values can be listed; issues and outcome spaces implement all
  three. Code that enumerates checks ``is_enumerable()``. A
  ``CountableInfiniteIssue`` (and a ``StrIssue``) is discrete but neither
  finite nor enumerable: it is sampled, never enumerated.
* [outcomes] Infinite issues sample from a configurable ``typical`` range:
  before, sampling was uniform over ``±sys.maxsize``, or returned
  ``inf``/``nan`` for reals. Copying an infinite issue keeps its type.
* [preferences] Normalizing a value function that is unbounded over its issue
  raises a clear ``ValueError``.
* [gb] ``WARNegotiator`` raises a clear error on infinite outcome spaces.
* [mechanisms] ``Mechanism.add`` still returns ``None`` when it refuses a
  negotiator, but now also emits ``NegmasNegotiatorRefusedWarning`` naming the
  reason.

**Fixes:**

* [deps] Lock patched versions of certifi, pillow, nbconvert, virtualenv,
  setuptools, tornado and filelock (security advisories).
* [preferences] ``LinearAdditiveUtilityFunction.normalize_for(to=...)`` and
  ``normalize(to=...)`` returned [0, 1] whatever ``to`` was. Normalizing over a
  non-Cartesian outcome space crashed; it now uses the generic path.
* [mechanisms] Seeded runs did not repeat: every mechanism step drew a random
  number once per wall-clock second even with ``pend_per_second=0``, so what
  every later draw saw depended on timing. The draw is now made only when
  ``pend_per_second`` is positive.
* [situated] An accepted negotiation request stored the ``uuid`` module itself
  as its id instead of the request's id.
* [preferences] ``ExpDiscountedUFun.random`` and ``LinDiscountedUFun.random``
  crashed when given a list of issues (the documented input). They take
  issues or an outcome space now, whatever the base ufun type expects.
* [preferences] ``WeightedUtilityFunction.random`` and
  ``ComplexNonlinearUtilityFunction.random`` stored the reserved-value range
  itself as the reserved value instead of sampling from it, and passed
  ``normalized`` to their components as the reserved value.
* [preferences] ``LambdaFun``/``LambdaMultiFun.minmax`` clipped the maximum to
  ``max_value`` instead of widening it.
* [preferences] Pareto samplers: ``pareto_outcomes()`` dropped every outcome
  with negative utility (its default ``min_util`` was 0); it now keeps the
  whole front. ``IPSParetoSampler`` clamped negative partial utilities to 0 and
  returned dominated outcomes.
* [outcomes] Scenarios whose domain holds a ``ListIssue`` or ``RecordIssue``
  failed to load (``No module named 'negmas.negmas'``): short type names
  resolve as ``negmas.<Name>``, and the new classes were not exported there.
  ``SingletonIssue``, ``SingletonOutcomeSpace``, ``UFunConstraint`` and
  ``UtilityFunctionAdapter`` had the same problem.
* [typing] Annotations in ``genius/negotiator.py``, ``situated/world.py`` and
  ``scripts/negotiate_core.py`` named ``Agent``, ``Action`` and ``Any`` without
  importing them, so type checkers and ``typing.get_type_hints`` could not
  resolve them.
* [docs] The ``NiceTitForTatNegotiator`` docstring no longer emits an
  "Unexpected indentation" warning in the docs build, and its grouped
  parameter descriptions now match the code.

Release 0.16.0
--------------

**Changes:**

* [situated] ``World._step_negotiations`` no longer loops forever on a negotiation
  that ends before it starts. A mechanism left with fewer than two negotiators and
  no ``dynamic_entry`` gives up without ever starting, and the world decided whether
  to keep stepping it with ``not state.ended`` -- but ``ended`` implies ``started``
  by design, so it read False forever and the mechanism was stepped indefinitely. A
  finite ``negotiation_speed`` masked this by capping the passes per world step;
  with ``negotiation_speed=None`` the loop never terminated and only the world's
  wall-clock ``time_limit`` broke it out. The same predicate was wrong in two more
  places (the running-negotiation filters in ``_step_negotiations``' bookkeeping).

  ``ended`` keeps its meaning exactly -- it still implies ``started``, so downstream
  code reading it as "ran, then concluded" is unaffected. The stepping decision now
  uses a new property, ``MechanismState.ended_or_never_started``, which is ``ended``
  widened to the two ways a negotiation stops without starting: it was abandoned for
  lack of negotiators (the new ``ended_without_starting`` flag) or a step/time limit
  was already exceeded at the first step (``timedout``). Use it, not ``ended``, to
  decide whether a mechanism still needs stepping; ``Mechanism`` exposes it too.

* [deps] Require ``setuptools>=83.0.0``. Versions below that are affected by
  CVE-2026-59890, in which a Unicode normalization collision (NFC/NFD) on macOS
  APFS/HFS+ lets a file bypass its ``MANIFEST.in`` exclusion and be included in
  an sdist. ``setuptools`` is a declared runtime dependency, so the bound is
  raised here rather than left to the environment.

* [helpers] Parallel runs no longer share one random stream. Every worker
  process re-imports negmas and re-applies ``NEGMAS_RAND_SEED`` for itself, so
  a seeded tournament had all of its workers starting from the *same* stream:
  two tasks drawing the same sequence returned the same result, and repetitions
  of one configuration collapsed onto a single outcome instead of sampling the
  variation they exist to measure. Each dispatched task is now seeded from its
  own index (``negmas.helpers.rand.task_seed``, derived with numpy's
  ``SeedSequence``), so tasks are independent, a run reproduces whatever the
  scheduling order or worker count, and a serial run reproduces a parallel one.
  Unseeded runs are dispatched exactly as before -- the task is not wrapped at
  all when no seed is in effect. Libraries that dispatch their own parallel
  work rather than going through ``negmas.helpers.parallel`` can get the same
  behaviour from the public ``task_seed(index)`` and ``apply_seed(seed)``.

* [helpers] Every random number generator NegMAS uses can now be seeded from a
  single switch, so a whole run can be reproduced. Set ``NEGMAS_RAND_SEED`` (or
  the ``rand_seed`` config key) to an integer before a run and both the global
  ``random`` and ``numpy.random`` generators are seeded with it as
  ``negmas`` is imported; leaving it unset keeps the previous behaviour of
  drawing fresh entropy every run, and ``NEGMAS_RAND_SEED=random`` asks for that
  explicitly. The same can be done in-process with
  ``negmas.helpers.rand.seed_all(42)``, and libraries built on NegMAS can attach
  their own generators to the switch with ``register_seeder()`` -- a seeder
  registered after a seed is already in effect is called immediately with it, so
  import order does not matter. Seeding is best-effort: a generator that cannot
  be seeded warns rather than raising, and the unset default does not add
  anything to ``import negmas``.

* [cli] New ``negmas seed`` command printing every environment setting that
  makes a run reproducible -- ``NEGMAS_RAND_SEED`` plus the seeding knobs of
  the common libraries used alongside NegMAS, including ``PYTHONHASHSEED``,
  which cannot be set from inside a running process. Apply them to a shell
  with ``eval "$(negmas seed 44)"``, or use ``--no-export`` to get bare
  ``NAME=VALUE`` lines for a ``.env`` file.

* [inv_ufun] The presorting inverters' nearest-utility search is vectorized.
  ``_nearest_around`` opened by overwriting the search radius its caller passed,
  so every call walked the entire utility array in a Python loop. ``worst_in``
  and ``best_in`` call it on each concession step, which made it the single
  largest cost of a negotiation on a large domain: 13ms a call, and 2.204s of
  the 3.450s a 100-step Boulware-vs-Boulware negotiation took on the ANAC-2026
  Travel domain (188,160 outcomes) -- 64% of the runtime, paid by every
  negotiator that concedes toward a utility target. The scan still considers
  every entry, because the array is not sorted end to end and so cannot be
  bisected; what changes is that the per-entry work is numpy's rather than the
  interpreter's. Results are unchanged, ties included, and ``n`` is now
  documented as accepted and ignored rather than silently discarded.

* [preferences] Scenarios can optionally carry their ufuns' inverses on disk,
  so repeated negotiations over the same scenario skip re-inverting. Save with
  ``dumpas(..., save_inverse=True)`` and load with
  ``Scenario.load(..., load_cached_inverse=True)``; both halves are opt-in and
  default to off. Saving without ``save_inverse`` deletes any cache in the
  folder, while ``update()`` preserves it. A cache is only reused when the
  outcome space, reserved value and inverter configuration all match and
  re-evaluating the ufun reproduces the stored utilities; anything else rebuilds.
  Modifying a ufun disables its cache (call ``mark_modified()`` for in-place
  mutation). Non-stationary and constrained ufuns are never cached. Arrays are
  stored as ``.npz`` read with ``allow_pickle=False``. Inverters consult the
  cache in their own ``init()``, so every negotiator benefits.
  Remarks:

  - ``invert()`` now keys its cache on the inverter kwargs as well as the type,
    so a call with a different configuration no longer silently returns an
    inverter built with another one.
  - Genius XML does not preserve issue types, so a cache saved alongside XML is
    usually rejected on reload and rebuilt.

* [outcomes] Integer range issues now support an optional ``step`` (defaulting
  to ``1``) giving the stride between consecutive values, so an issue taking
  the even values between 0 and 10 (inclusive) can be created with either
  ``make_issue((0, 10), step=2)`` or ``make_issue((0, 10, 2))``. A three-valued
  tuple is read as ``(min, max, step)`` -- but only when the third value is not
  larger than ``max - min`` (otherwise a ``ValueError`` is raised, as before).
  When the range is not a whole multiple of the step, the maximum is clamped
  down to the last attainable value (``(0, 10, 3)`` yields ``0, 3, 6, 9`` with
  ``max_value == 9``), which keeps ``all``, ``cardinality``, ``value_at``,
  ``contains`` and all sampling/generation methods consistent and makes the
  representation idempotent. ``Issue.step`` is available on every issue type
  (``1`` unless a stride was requested), ``Issue.__eq__`` now takes it into
  account, and ``Issue.intersect`` preserves it when the two grids align.
  Remarks:

  - A step is only supported for integer ranges; passing one for a continuous
    or infinite range (or a list of values) raises ``ValueError``.
  - Genius XML cannot express a stride, so a stepped issue is written as an
    enumerated discrete issue (values are preserved; as for any discrete
    issue they are read back as strings). YAML/``Scenario`` round-trips
    preserve the issue exactly.
  - Behavior is unchanged in every respect when no step is given.

* [tournaments] Added ``negmas.tournaments.analysis``, a new post-tournament
  game-theoretic and statistical analysis package (AI-assisted; see the
  README's "AI Assistance Disclosure"):

  - Loaders (``load_records``/``records_from_simple_results``/``records_from_path``/
    ``records_from_situated``) convert a tournament result -- in memory
    (``SimpleTournamentResults`` from ``cartesian_tournament``, or a situated
    ``TournamentResults``), on disk, or an already-normalized DataFrame --
    into one common long-format record table. The situated adapter only
    decomposes worlds whose number of *competitor* agent types (excluding
    ``non_competitors``, per the tournament's ``n_competitors_per_world``) is
    exactly 2; other worlds are skipped with a warning since a pairwise
    payoff matrix is not well defined for them.
  - ``payoff.build_payoff_table``/``iterated_elimination`` build the empirical
    pairwise payoff matrix (with a same-strategy self-play diagonal
    precondition) that every method below consumes.
  - ``equilibria``: pure symmetric Nash equilibria and the "EGTA based
    evaluation" method, deviation regret, Nash-averaging/NE-regret ranking,
    and optional mixed-strategy Nash equilibria via ``nashpy`` (new
    ``negmas[egta]`` extra).
  - ``ranking``: Sequential Elimination Ranking and Tournament Evaluation --
    both from de Jonge's "Introduction to Automated Negotiation", chapter 6.
  - ``dynamics``: symmetric and asymmetric (two-population) replicator
    dynamics.
  - ``significance``: pairwise statistical-significance testing (paired and
    unpaired t-test, rank-sum, Kolmogorov-Smirnov) with Bonferroni/Holm/
    Benjamini-Hochberg corrections, and per-strategy normality diagnostics
    (skewness/kurtosis, Shapiro-Wilk, D'Agostino K²).
  - ``plotting``/``significance``: optional matplotlib/networkx plots for
    every method above (payoff heatmap, deviation graph, replicator-dynamics
    trajectories, ranking bar charts, significance heatmap/marks).
  - ``report.analyze_tournament``: one-call orchestration running every
    method above and optionally saving results (and plots) to disk; usable
    fully post-hoc on any in-memory or on-disk tournament result, or
    automatically via ``cartesian_tournament(..., run_analysis=True,
    analysis_plots=True)``, which saves everything under ``<path>/analysis``.

* [tournaments] Added two opt-in features to ``cartesian_tournament``
  (and pass-through support in ``continue_cartesian_tournament``):

  - A thread-pool executor (``executor="thread"``, default remains
    ``executor="process"``) alongside the existing process-pool path, for
    I/O-bound negotiators (e.g. those making LLM API calls), avoiding
    per-task (de)serialization and process-spawn overhead. **Thread mode
    provides no per-negotiation timeout enforcement**: Python threads
    cannot be force-killed, so ``external_timeout`` is not enforced and a
    hung negotiation will not be terminated -- negotiators run this way
    must implement their own client-side I/O timeout. ``process_isolation=
    True`` combined with ``executor="thread"`` raises ``ValueError``.
    Backed by a new ``run_threaded_tasks``/``resolve_workers`` in
    ``negmas.helpers.parallel``.
  - Error-aware resume: ``retry_failed_on_resume``/``retry_timedout_on_resume``
    (both default ``False``) let ``path_exists="continue"`` re-run
    previously-failed or previously-timed-out negotiations instead of
    permanently treating any existing result file as done. Neither flag
    (nor ``executor``) is persisted into the saved tournament config, to
    avoid perturbing the stable per-negotiation ``run_id`` used for resume
    file-naming across all existing tournament directories.

* [preferences] Fixed ``LinearAdditiveUtilityFunction.normalize``/
  ``normalize_for`` ignoring constraints: the analytic per-issue
  canonicalization assumed each issue's value-function range is independent,
  so it normalized against the unconstrained outcome range even when
  constraints removed the extreme outcomes (e.g. a constraint ``0 < x < 2``
  left the constrained min mapping to ``0.4`` instead of ``0``). When the
  ufun has constraints, ``normalize_for`` now falls back to the generic
  minmax-based scaling inherited from ``BaseUtilityFunction``, which
  respects constraints via ``extreme_outcomes``/``minmax``.

* [inout] ``Scenario.calc_extra_stats`` now reports Kalai, Kalai-Smorodinsky,
  and max-welfare solution concepts alongside Nash — both the global
  (``kalai_utils``/``kalai_outcome``, ``ks_utils``/``ks_outcome``,
  ``max_welfare_utils``/``max_welfare_outcome``) and the bilateral
  (``bilateral_kalai_*``/``bilateral_ks_*``/``bilateral_max_welfare_*``)
  variants, mirroring the existing Nash reporting and honoring the
  ``convex_hull`` switch. Also fixed a pre-existing copy-paste bug where the
  stats-present branch assigned ``nash_outcomes`` to ``nash_utils``.

* [preferences] Added a ``convex_hull: bool`` evaluation-model switch to
  every user-facing optimality/distance/plotting entry point so a
  computation runs entirely under the ``P∞`` (multiple-negotiations /
  convex-hull) model or entirely under the ordinary single-negotiation
  ``P`` model — never a mix. The switch is on ``calc_scenario_stats``,
  ``ScenarioStats`` (carried on the stats object so
  ``calc_outcome_distances``/``calc_outcome_optimality`` honor it without a
  separate parameter), ``Scenario.calc_stats``/``calc_extra_stats``/
  ``plot``/``save_plots``, the ``Mechanism`` solution methods
  (``pareto_frontier``, ``nash_points``, ``kalai_points``,
  ``modified_kalai_points``, ``max_welfare_points``,
  ``max_relative_welfare_points``) and ``to_completed_run``, and the
  plotters (``plot_2dutils``/``plot_offline_run``/``plot_mechanism_run``).
  Completed the convex-hull bargaining family: new
  ``max_relative_welfare_points_convex_hull`` and a ``subtract_reserved_value``
  parameter on ``kalai_point_convex_hull``/``ks_point_convex_hull`` for the
  modified variants. Under ``P∞``, the Nash/Kalai/KS solutions are mixtures
  (a utility point realized by a lottery over hull vertices, not any single
  outcome), so ``ScenarioStats`` stores the utility point with empty
  ``*_outcomes``; the Pareto distance uses the continuous convex-hull
  frontier (``dist_to_convex_hull_frontier``, 2-negotiator; discrete
  fallback otherwise). Covered by tests in ``tests/core/test_preferences.py``
  and the smoke script ``coding_agents/test_convex_hull_switch.py``.

* [preferences] Fixed ``pareto_frontier_convex_hull`` (the ``P∞``
  multiple-negotiations Pareto frontier of Mohammad 2023,
  https://ieeexplore.ieee.org/document/10405386) raising
  ``scipy.spatial.QhullError`` on (near-)collinear or otherwise
  lower-dimensional input (e.g. any two-issue zero-sum scenario, where every
  point lies on one line) — previously documented as an accepted limitation,
  now handled by projecting degenerate point sets onto their affine span
  before computing the hull. This uncovered two deeper, pre-existing
  correctness bugs in the same function that made it effectively unusable
  even on non-degenerate input: an internal ``reduce()`` fold silently
  changed the type of its accumulator partway through (points became
  indices), raising ``ValueError`` on almost any input with 3 or more
  points; and the returned indices were an identity permutation of the
  input rather than the actual frontier, since the "filtered" result of the
  onion-peeling loop was never connected back to the indices being
  returned. The function is rewritten to correctly implement its documented
  semantics — mixture (lottery) domination verified via linear programming,
  not just point-wise comparison — and gains test coverage in
  ``tests/core/test_preferences.py``.

* [negotiators] Exposed the hardcoded constants used by every negotiator as
  constructor hyperparameters, so hyperparameter search can tune them without
  hand-building components. Covers first-party components
  (``HybridOfferingPolicy``, ``FastMiCROOfferingPolicy``,
  ``NiceTitForTatOfferingPolicy``, ``KindConcessionRecommender``, the
  ``PolyAspiration``/``ExpAspiration`` curve exponents, ...), first-party
  negotiators (``Hybrid``, ``MiCRO``, ``FastMiCRO``, both tit-for-tats,
  ``CAB``/``CAN``/``CAR``, ``WAB``/``WAR``/``WAN``,
  ``LimitedOutcomesNegotiator``, ``SimpleNegotiator``), and 211 of the 217
  constants in the transcompiled Genius/ANAC ports
  (``gb.components.genius``), which now also accept
  ``offering_params``/``acceptance_params``/``model_params``. Also fixed two
  latent bugs found while wiring this up: ``HybridOfferingPolicy``'s four
  Bezier parameters were silently overwritten on every
  ``on_preferences_changed`` (``NaN`` is now the documented "auto" sentinel,
  so user-supplied values survive), and several CAB/WAR/Nice negotiators
  discarded a caller-supplied ``offering`` component via
  ``kwargs["offering"] = X()`` instead of ``setdefault``.

* [preferences] **New** value functions: ``TrapezoidalFun``, ``GaussianFun``,
  ``AggregatingFun`` (weighted sum of value funs, with optional 0-1
  normalization), ``BiasedFun`` (adds a bias to value funs like
  ``IdentityFun``/``LinearFun`` that don't have one), and
  ``MultiModalTrapezoidalFun``/``MultiModalGaussianFun`` (tuple-parameterized
  mixtures built on ``AggregatingFun``). ``docs/value_functions.rst`` is now a
  full gallery with a generated figure for every single- and multi-issue value
  fun type.

* [situated] Fixed ``World`` breaking negotiations mid-flight when
  ``negotiation_speed`` was finite. ``_step_negotiations`` budgeted the
  per-simulation-step negotiation allowance by counting *passes* over the
  mechanisms instead of negotiation *rounds*. A pass is not a round: sync
  controllers answer with ``WAIT`` until they have collected offers from all
  their parallel negotiations (a WAIT does not advance ``state.step``), and
  mechanisms stepped one offer at a time (``atomic_steps``) take two passes per
  round. So even ``negotiation_speed > neg_n_steps`` could exhaust the budget
  before a negotiation finished; the unfinished negotiation was then killed and
  broke spuriously with ``(REJECT, None)``. The budget is now counted in rounds
  actually advanced during the step (halved for ``atomic_steps`` mechanisms), so
  ``negotiation_speed >= neg_n_steps`` always runs every negotiation to
  completion within the step, matching ``negotiation_speed=None``.

* [situated] Added world-level and per-agent annotations on the ``World``/``Agent``
  side, mirroring the mechanism-side annotations exposed through the NMI.
  ``World(annotation=...)`` stores a common metadata dict accessible to every agent
  through ``awi.annotation`` (and recorded in ``world.params["annotation"]``), the
  direct analogue of ``Mechanism(annotation=...)`` -> ``nmi.annotation``.
  ``World.join(agent, annotation=...)`` accepts a per-agent annotation that is merged
  with the world annotation (per-agent keys override world keys for that agent only),
  mirroring ``Mechanism.add(negotiator, annotation=...)``. ``Agent(private_info=...)``
  adds a fully-private channel exposed via ``agent.annotation`` / ``agent.private_info``
  that is never shared with the world or other agents, mirroring
  ``Negotiator(private_info=...)``. Note the same naming split as on the negotiator
  side: ``awi.annotation`` is the shared/per-agent-merged dict, while
  ``agent.annotation`` is the fully-private one.

* [gb] Fixed ``MAPNegotiator`` silently dropping its
  ``private_info["opponent_ufun"]`` registration.  The first ``UFunModel`` among
  the negotiator's ``models`` is registered under the ``opponent_ufun`` discovery
  key (backing the ``Negotiator.opponent_ufun`` property), but it was written to a
  local dict *before* ``super().__init__`` re-initialised ``_private_info`` from
  the ``private_info`` kwarg, wiping the registration whenever no explicit
  ``private_info`` was passed.  The dict is now routed through kwargs so the base
  class and the registration share the same object.

* [models] Recovered additional opponent models from Baarslag et al. (2016),
  *Learning about the opponent in automated bilateral negotiation* (JAAMAS
  30:849-898), filling gaps in the survey's Table-2 taxonomy.  New preference
  profile (``UFunModel``) estimators in ``negmas.gb.components.models`` (mirrored
  in ``negmas.sao.components.models``): ``ConcessionRatioUFunModel`` (Niemann &
  Lang) and ``ValueDifferenceUFunModel`` (Carbonneau & Vahidov) and
  ``KDEWeightUFunModel`` (Coehoorn & Jennings) for issue-weight learning
  (§5.3.1); ``LuceProfileClassifierModel`` (Lin et al.) for Bayesian
  profile classification (§5.3.2); and ``CandidateEliminationModel`` for the
  ordinal acceptable-offer heuristic (§5.3.4).

* [models] New framework-agnostic opponent-attribute models in ``negmas.models``:
  ``ReservationValueModel`` family (``ConcessionExtrapolatingReservationModel``,
  ``BayesianReservationValueModel`` after Zeng & Sycara) for reservation-value
  estimation (§5.1.1); and offering-strategy forecasters
  ``PolynomialOfferingModel`` (Papaioannou et al.), ``DerivativeOfferingModel``
  (Brzostowski et al.) and ``MarkovChainOfferingModel`` (Narayanan & Jennings)
  added to ``negmas.models.strategy`` (§5.4).

* [registry] Registered the new preference-profile models under the existing
  ``model`` component type and added three new component types —
  ``reservation-model``, ``deadline-model`` and ``offering-model`` — covering the
  non-ufun opponent-attribute models.

* [genius] Refactored the transcompiled Genius BOA components from single modules
  (``genius/models.py``, ``genius/acceptance.py``, ``genius/offering.py``) into
  packages with one concern per file.  All public names are re-exported as
  before; no import changes needed.

* [inv_ufun] Refactored ``inv_ufun.py`` into a package (``inv_ufun/``) with one
  class per file.  All public names are re-exported from
  ``negmas.preferences.inv_ufun`` as before; no import changes needed.

* [inv_ufun] **New** ``BIDSInverseUtilityFunction``: implements the BIDS
  (Bidding using Diversified Search) algorithm from Koça et al. (2024).
  Builds a dynamic-programming table in ``init()`` (``O(|I|·|V|·10^p)``) that
  allows ``one_in()`` queries in ``O(1)`` and ``some()`` in ``O(n_samples)``.
  Scales to outcome spaces with 10^200+ outcomes.  **Only works with
  ``LinearAdditiveUtilityFunction`` / ``LinearUtilityFunction``**; raises
  ``TypeError`` for other ufun types.

* [inv_ufun] **New** ``AdaptiveInverseUtilityFunction``: automatically selects
  the best concrete inverter based on ufun type and outcome-space size.
  Delegates to ``PresortingInverseUtilityFunction`` for spaces with
  ≤ ``max_presorting_outcomes`` outcomes (default 10^6, exact), and to
  ``BIDSInverseUtilityFunction`` for larger additive spaces (approximate but
  scalable).  Recommended entry-point for code that should work across a wide
  range of domain sizes.

* [inv_ufun] Renamed ``PresortingInverseUtilityFunction`` (waypoint-based,
  legacy) → ``PresortingLegacyInverseUtilityFunction`` and the previously
  un-waypointed sibling ``PresortingInverseUtilityFunction2`` →
  ``PresortingInverseUtilityFunction`` (new default).  Empirical benchmarks show
  the waypoint coarse-search is ~2× *slower* than a direct numpy ``searchsorted``
  at every tested scale (100 – 10^6 outcomes), so the simpler variant is now
  canonical.  ``PresortingLegacyInverseUtilityFunction`` is kept for backward
  compatibility.

* [pareto_sampler] **New** ``pareto_sampler`` sub-package introducing the
  ``ParetoSampler`` protocol for *trade-off queries* (finding Pareto-optimal
  outcomes given an estimate of the opponent's utility function) and
  ``IPSParetoSampler``, an implementation of the IPS (Iterative Pareto Search)
  algorithm from Koça et al. (2024).  The opponent utility function is accessed
  via ``Negotiator.opponent_ufun`` (``None`` when no estimate is available).

* [gb] **New** ``NiceTitForTatNegotiator`` (with its components
  ``NiceTitForTatOfferingPolicy``, the ``ACCombi`` acceptance condition, and the
  opponent models ``FrequencyLinearUFunModel`` / ``FrequencyUFunModel`` /
  ``PeekingOpponentModel``): a negmas port of Baarslag, Hindriks & Jonker's
  Nice Tit for Tat agent that reproduces the Genius reference behaviour —
  reciprocal concession measured in the agent's own utility, a Nash-aiming
  target with a discount/time concession bonus, an opponent-attractive ("nice")
  bid selected via a ``ParetoSampler``, and the reference ``makeAppropriate``
  guard.  ``target`` selects the bargaining solution to aim for
  (``nash``/``kalai``/``kalai_smorodinsky``/``max_welfare``/``max_relative_welfare``).
  Re-exported from ``negmas.sao.negotiators``.

* [gb] **Fix** ``GPerfectModel`` (the Genius ``PerfectModel`` oracle) was a
  non-functional placeholder — its ``update()`` was a stub, the opponent ufun
  was never stored and ``eval``/``eval_normalized`` always returned ``0.5``.
  It is now a working oracle: it accepts the opponent's true ufun via
  ``ufun=`` and delegates ``eval``/``eval_normalized`` to it, sharing the
  single code path of ``PeekingOpponentModel`` (de-duplicated). Any Genius
  opponent model — e.g. ``GScalableBayesianModel`` (the port of Nice Tit for
  Tat's own ``BayesianOpponentModelScalable``) — can also be passed to
  ``NiceTitForTatNegotiator`` via ``opponent_model_type=``.

* [pareto_sampler] **API change**: ``ParetoSampler`` implementations now take
  configuration only in their constructors; the operands (own and opponent
  ufuns) are supplied to ``init(ufun=..., opponent_ufun=...)`` — where the
  expensive frontier build happens.  A single instance can therefore be
  re-``init``-ed with new operands instead of recreated, and
  ``BaseUtilityFunction.make_pareto_sampler`` now reuses one cached instance,
  re-initialising it when the opponent estimate changes.  **New**
  ``BruteForceParetoSampler`` (exact, works with any ufun) uses the vectorised
  ``pareto_frontier_numpy`` (~200× faster than the O(n²) ``pareto_frontier_bf``).

* [pareto_sampler] **New** ``AdaptiveParetoSampler`` (exported also as
  ``DefaultParetoSampler``) and it is now the default used by
  ``BaseUtilityFunction.make_pareto_sampler`` (and by the Nice Tit for Tat
  offering policy). It dispatches on the outcome-space size — determined in
  ``init`` from the supplied ufun — using the exact ``BruteForceParetoSampler``
  for small spaces (``cardinality <= max_bruteforce_outcomes``, default 10_000)
  and a scalable backend (``MOBANOSParetoSampler`` by default, or
  ``IPSParetoSampler`` for very large additive domains) otherwise, falling back
  to brute force when the large backend cannot handle the ufuns.

* [inv_ufun] **New** ``closest(target, normalized=False)`` query on the
  ``InverseUFun`` protocol and all inverters: returns the single outcome whose
  utility is closest to a target (``argmin_ω |u(ω) - target|`` — the
  utility-lookup query of Koça et al. 2024, distinct from the range-based
  ``one_in``). Exact for the enumerating/sorted inverters (BruteForce,
  Presorting, PresortingLegacy) and BIDS; approximate (by design) for the
  sampling / MCTS / attribute-planning inverters.

* [models] **New** opponent-attribute model types filling the two families from
  Baarslag et al. (2016) Table 2 that were missing from ``negmas.models``: a
  deadline family (``DeadlineModel`` / ``ConcessionExtrapolatingDeadlineModel``,
  §5.2) and an offering-strategy family (``OpponentOfferingModel`` /
  ``TimeSeriesOfferingModel``, §5.4). All four attribute families are now
  exported from ``negmas.models``.

* [gb/registry] The new ``NiceTitForTatNegotiator`` and its components
  (``NiceTitForTatOfferingPolicy``, ``ACCombi``, ``PeekingOpponentModel``) are
  registered in the built-in registry, and a set of previously-unregistered
  built-in negotiators/policies were added too (time-based following /
  offer-oriented negotiators, the comparator/ranker/sorter elicitation
  negotiators, and the ``CAB``/``WAR``/``MiCRO``/``FastMiCRO``/``Hybrid``/``TFT``
  offering and ``TFT``/``MiCRO``/``AcceptFinalOffer``/``ACLastFractionReceived``
  acceptance policies).

* [common] Renamed the two ambiguous ``NegotiatorInfo`` classes so the name is
  unambiguous: ``negmas.common.NegotiatorInfo`` (the ``name``/``id``/``type``
  descriptor returned by ``Mechanism.participants``) → ``NegotiatorDescriptor``,
  and ``negmas.negotiators.common.NegotiatorInfo`` (the
  ``(negotiator, context)`` pairing used by ``Controller``) → ``NegotiatorEntry``
  (now a typed ``NamedTuple``). ``NegotiatorInfo`` at the top level now
  unambiguously refers to the registry's ``NegotiatorInfo``.

* [preferences] ``pareto_frontier``: ``n_discretization`` now applies only to
  continuous issues (fully-finite outcome spaces are always enumerated exactly),
  and outcomes whose utility is non-finite for any ufun are skipped so
  opponent-model stand-ins can be passed safely.  Documented the relative speed
  of the individual ``pareto_frontier_*`` extractors — and flagged the actually
  broken ``pareto_frontier_numpy_faster`` (raises ``IndexError``) and the
  effectively-hanging ``pareto_frontier_of`` — in the module and method
  docstrings. (A later pass corrected ``pareto_frontier_convex_hull``'s
  docstring, which had wrongly been flagged as broken too: it deliberately
  computes the *multiple-negotiations* Pareto frontier ``P∞`` of Mohammad
  (2023, "Evaluating Automated Negotiations",
  https://ieeexplore.ieee.org/document/10405386) — the convex-hull
  restriction is by design, not a bug, though it still raises ``QhullError`` on
  (near-)collinear inputs.)

* [inv_ufun] Added comprehensive performance benchmark
  (``coding_agents/benchmark_all_inverters.py``) comparing all inverters across
  outcome spaces from 25 to 10^200.  Results are documented in the
  ``negmas.preferences.inv_ufun`` module docstring.

* [inv_ufun] Documented a strict-vs-clamping taxonomy across all inverters in
  their class docstrings, and reclassified ``SamplingInverseUtilityFunction``
  from strict to **clamping** (its ``worst_in``/``best_in`` now fall back to a
  boundary outcome when the requested utility range is too narrow to sample,
  rather than returning ``None``). Strict inverters (``BruteForce``,
  ``PresortingInverseUtilityFunctionBruteForce``) return ``None`` for
  out-of-range queries; all others clamp to the nearest in-range outcome.

**Bug Fixes:**

* [sao] ``sao.components.models.ufun`` duplicated the ``UFunModel``,
  ``ZeroSumModel``, ``FrequencyUFunModel`` and ``FrequencyLinearUFunModel``
  implementations from ``negmas.gb.components.models.ufun`` instead of
  re-exporting them like its sibling modules (``weights.py``,
  ``classifier.py``, ``heuristic.py``) already did, leaving the
  ``Frequency*`` duplicates as ``NotImplementedError`` stubs. It now
  re-exports the ``gb`` implementations, so ``negmas.FrequencyUFunModel`` /
  ``negmas.FrequencyLinearUFunModel`` (both resolved through ``sao``) are
  fully functional.

* [gb] ``NiceTitForTatOfferingPolicy`` read the opponent model via
  ``getattr(self.negotiator, "opponent_model", None)`` — a property only
  ``NiceTitForTatNegotiator`` itself defines — instead of the standard
  ``Negotiator.opponent_ufun`` property that every ``UFunModel`` component
  populates automatically. Simplified to direct attribute access (no
  ``getattr`` needed; ``opponent_ufun`` is always defined and was already
  guaranteed non-``None`` at that point).

* [preferences] ``BIDSInverseUtilityFunction``, ``MCTSInverseUtilityFunction``
  and ``AttributePlanningInverseUtilityFunction`` all built their per-issue
  value lists via ``list(issue.all)``, which raises ``ValueError`` for any
  continuous issue (it is uncountable) — crashing ``init()`` for any additive
  ufun with a real-valued issue, including through
  ``AdaptiveInverseUtilityFunction`` whenever a continuous outcome space's
  infinite cardinality routed it to BIDS. Added a shared ``_issue_values()``
  helper that discretizes any non-discrete issue into ``continuous_levels``
  grid points via ``Issue.to_discrete()``.

* [preferences] A ``BaseFun`` nested inside another ``BaseFun``'s field (e.g.
  in ``AggregatingFun``/``BiasedFun``) was silently corrupted on save whenever
  the outer value fun was itself held by ``LinearAdditiveUtilityFunction`` /
  ``GLAUtilityFunction`` / ``GPAUtilityFunction`` /
  ``NonLinearAggregationUtilityFunction`` / ``PAUtilityFunction``, since the
  generic serializer bypassed the nested fun's own ``to_dict()``. Those five
  ufun classes now serialize each value fun via its own ``to_dict()``. (A
  follow-up commit also corrected a couple of ``TrapezoidalFun`` docstring
  doctest values left stale by its boundary-condition handling.)

* [helpers] ``Distribution.Real.prob`` used the (always-false) chained
  comparison ``self == val < EPSILON`` instead of comparing ``val`` to the
  point mass's location, so it never reported a nonzero probability except by
  accident. Fixed to ``abs(val - self._loc) < EPSILON``. Also added missing
  ``__radd__``/``__rsub__``/``__rmul__``/``__and__``/``__rand__`` operators
  and canonicalized distribution-family-name handling (``UNIFORM``/``NORMAL``
  constants and a ``canonical_distribution_type()`` helper accepting aliases
  like ``"norm"``/``"gaussian"``/``"unif"``) so naming is consistent across
  ``negmas.helpers.prob``.

* [preferences] ``BaseUtilityFunction.__call__`` no longer raises
  ``AttributeError`` for ufun-like objects (e.g. ``@define`` opponent models)
  that skip ``BaseUtilityFunction.__init__`` and therefore lack
  ``_invalid_value`` / ``_constraints``; such objects can now be used anywhere a
  ufun is accepted (``pareto_frontier``, the bargaining-solution calculators, a
  ``ParetoSampler``).

* [inv_ufun] ``SamplingInverseUtilityFunction`` was non-instantiable
  (``TypeError: Can't instantiate abstract class`` due to missing implementations
  of ``best``, ``max``, ``min``, ``within_fractions``, ``within_indices``,
  ``worst``).  Added all required methods, delegating to the wrapped ufun's own
  ``minmax()``/``extreme_outcomes()``.

* [inv_ufun] ``SamplingInverseUtilityFunction.best_in`` had a sign inversion
  (compared ``util < best_util`` instead of ``>``), causing it to return the
  *worst* outcome in a range rather than the best.

* [inv_ufun] ``PresortingInverseUtilityFunction.one_in`` called
  ``_indx_of_worst_in`` twice instead of pairing it with ``_indx_of_best_in``,
  so it always returned the same non-random outcome rather than sampling
  uniformly across the qualifying range.

* [inv_ufun] ``PresortingInverseUtilityFunction.one_in`` early-returned ``None``
  before the documented ``fallback_to_higher`` / ``fallback_to_best`` logic could
  trigger, silently discarding valid fallback outcomes.

* [inv_ufun] ``index_below_or_equal`` / ``_nearest_around`` could return outcomes
  outside the requested utility range, causing ``best_in``/``worst_in`` to return
  out-of-range results.  Replaced with textbook-correct bisection helpers in
  ``_common.py``.

* [inv_ufun] ``PresortingInverseUtilityFunctionBruteForce.reset()`` referenced
  ``self._orddered_outcomes`` (typo) instead of ``self._ordered_outcomes``,
  silently failing to clear state between ``init()`` calls.

* [inv_ufun] ``PresortingInverseUtilityFunctionBruteForce.some()`` fallback used
  a normalization-unaware comparison, producing incorrect results when the ufun
  range exceeded [0, 1].

* [gb] ``UtilBasedNegotiator`` now recovers from a ``None`` proposal (when the
  inverter finds no outcome in the requested aspiration range — e.g. a strict
  inverter queried out of range, or a clamping inverter whose fallbacks are
  exhausted) by falling back to the best outcome. Previously it returned
  ``None``, which the SAO mechanism treats as a refusal to propose, setting
  ``state.broken = True`` and ending the negotiation with no agreement.

* [inv_ufun] All clamping inverters (``BIDS``, ``MCTS``,
  ``AttributePlanning``, and ``SamplingInverseUtilityFunction``\ 's
  ``worst_in``/``best_in``) now apply the same fallback pattern as ``one_in``
  (expand the utility range upward, then return the nearest boundary outcome)
  so they never return ``None`` on a non-empty outcome space. Previously a
  too-narrow aspiration range (e.g. boulware asking for
  ``[0.99999997, 1.0]``) could make them return ``None`` and break the
  negotiation.

* [sao] Exposed the full trace API on ``SAONMI``: ``full_trace``,
  ``full_trace_with_utils``, ``full_trace_with_utils_df``, and
  ``negotiator_full_trace`` now delegate to the underlying mechanism so the
  NMI mirrors ``SAOMechanism``\ 's complete trace API.

* [preferences] ``HyperRectangleUtilityFunction`` normalization
  (``normalize``/``normalize_for``/``minmax``) now maps the affine range to
  ``[0, 1]`` with **exact** extrema computed via a max-weight clique over the
  rectangle-overlap graph (Helly's theorem for axis-aligned boxes) — no
  enumeration of the (up to 10^50) outcome space. Also serializes ``bias`` and
  fixes an ``oucome_ranges`` → ``outcome_ranges`` typo in ``from_dict``.

* [inout] ``Scenario.remove_dummy_issues()`` drops single-value placeholder
  issues (e.g. the lenient Genius reader's ``DUMMY_ISSUE``), folding their
  constant contribution into the ufun bias so utilities are preserved.
  Genius loading of all-numeric ufuns now keeps the per-issue value functions
  instead of folding slope/bias into the weights (which produced negative
  weights that broke the canonical form on reload). Also removed an
  unhashable ``@lru_cache`` from ``ConstFun.minmax``.

* [outcomes] New ``negmas.outcomes.discretizers`` framework: a ``Discretizer``
  protocol plus grid-based and utility-aware balanced discretizers
  (variance/quantile and outcome-count-in-bins, over one or many ufuns, with
  optional ``full_grid`` coordinate-descent / ``differential_evolution``
  optimization). New ``SubsetCartesianOutcomeSpace`` enumerates/validates an
  explicit outcome subset while keeping ``.issues``.
  ``OutcomeSpace.to_discrete`` gains a ``method=`` argument accepting a
  Discretizer name/class/instance.

* [preferences] Reconciled normalization around a single funnel:
  ``normalize``/``normalize_for`` are thin wrappers over one
  ``normalize_all_for`` shared by every ufun type;
  ``AffineUtilityFunction`` maps the reserved value through the full affine
  map; normalizing an affine ufun to ``[0, 1]`` returns the Method-3 canonical
  ``LinearAdditive`` form (weights sum to 1) that round-trips to Genius XML;
  and constant/zero-weight affine ufuns now normalize to a
  ``ConstUtilityFunction`` instead of raising.

* [outcomes] Made ``outcome_space`` truthiness safe:
  ``DiscreteCartesianOutcomeSpace.__len__`` overflows ``Py_ssize_t`` on large
  spaces (a product of issue cardinalities), so any ``if outcome_space`` test
  raised ``OverflowError`` — replaced with explicit ``is None`` checks across
  the codebase and added ``__bool__`` (``cardinality > 0``) as
  defense-in-depth. Also restored generator/iterator support in
  ``os_or_none``\ 's ``outcomes`` branch.

* [registry] Registered the Python-native Genius BOA negotiators
  (``GBoulware``, ``GConceder``, ``GLinear``, ``GHardliner``,
  ``GHardHeaded``, ``GAgentK``, ``GAgentSmith``, ``GNozomi``, ``GFSEGA``,
  ``GCUHKAgent``, ``GAgentLG``, ``GAgentX``, ``GRandom``) unconditionally,
  since they run natively without the Java Genius bridge.

Release 0.15.8
--------------

**Changes:**

* [cartesian] ``cartesian_tournament`` gained two parameters that give callers
  control over process isolation and how unserializable tasks are handled
  (both threaded through the saved config so continued tournaments keep the
  setting):

  * ``process_isolation``: ``None`` (auto, the previous behavior), ``True``
    (always isolate each task in its own process), or ``False`` (run in-process,
    skipping the per-task serialization/spawn cost; warns if a finite timeout is
    set since it cannot be hard-enforced in-process).
  * ``allow_inline_fallback``: when ``False``, a task whose payload cannot be
    cloudpickled is failed via ``on_error`` with ``UnserializableTaskError``
    (recorded as a failed run with the reserved value for every negotiator)
    instead of silently running unprotected in-process and losing the
    ``external_timeout`` hard-kill guarantee.

  ``run_isolated_tasks`` now always surfaces an in-process fallback, printing the
  offending negotiator class names and the exact serialization error to stderr
  and via ``warnings`` (defeating Python's once-per-site dedup) rather than
  swallowing the exception.

**Bug Fixes:**

* [fix] ``SAOMechanism.full_trace`` now records the negotiator(s) that
  *accepted* an offer in the ``responses`` dict instead of the proposer. An
  off-by-one in ``get_acceptances`` started counting acceptances at the
  proposer's own index, so an accepted offer (e.g. an immediate agreement) was
  mislabeled with the proposer's id rather than the acceptor's. The range now
  starts one past the proposer, wrapping correctly for >2 negotiators. The
  offerer's *implicit* acceptance is excluded when ``offering_is_accepting`` is
  ``True``; when it is ``False`` the offerer's *explicit* acceptance is recorded.

Release 0.15.7
--------------

**Changes:**

* [build] Relaxed ``requires-python`` back to ``>=3.10`` so the package can be
  *installed* on Python 3.10 again. Note that 3.10 is **not** officially
  supported: it is not in the test matrix and not advertised in the trove
  classifiers (3.11+ only). Use it at your own risk.

**Bug Fixes:**

* [fix] Serialization no longer drops fields of shared, acyclic references.
  ``serialize()`` used a single cumulative visited-set as its cycle guard, so a
  value appearing more than once in the tree (e.g. one outcome space reused
  across several negotiation threads) had its fields dropped on the second
  occurrence, and ``from_dict()`` then failed to rebuild it (e.g.
  ``DiscreteCartesianOutcomeSpace.__init__() missing 1 required positional
  argument: 'issues'``). The guard is now scoped to the current ancestor path
  (copy-on-add), so genuine cycles are still caught while shared acyclic
  references round-trip in full.

**Tests / CI:**

* [test] Loosened the wall-clock ratio bounds in
  ``test_relative_time_time_based_limits`` from ``[2.5, 3.5]`` to ``[2.0, 4.0]``;
  the theoretical ratio is 3.0 but scheduling jitter on loaded CI runners pulled
  it below 2.5, causing spurious failures.

Release 0.15.6
--------------

**Changes:**

* [breaking] Dropped support for Python 3.10; the minimum supported version is
  now Python 3.11. ``requires-python`` and the CI matrix were updated
  accordingly.

* [feat] New process-isolated task runner ``negmas.helpers.run_isolated_tasks``
  (backed by ``pebble.ProcessPool``) with a per-task timeout that actually
  fires: a negotiation stuck in an infinite loop (even inside a C extension) is
  killed and its worker replaced, while the rest of the run continues. Workers
  are recycled after a bounded number of tasks, the scheduling window is
  bounded, and task payloads are serialized with cloudpickle so locally defined
  negotiators/ufuns (closures, lambdas) survive the trip. Both world
  (``Tournament``-based) and ``cartesian_tournament`` parallel runs now route
  through it.

* [deps] Upgraded to ``kaleido>=1.0`` (and ``plotly>=6.1.1``) for plotly static
  image export, dropping the old ``kaleido<1.0`` pin. ``kaleido>=1.0`` drives a
  system Chrome instead of bundling one, so on a headless server/CI runner with
  no browser ``negmas`` now provisions a private Chrome for Testing build on
  demand (once, into the user cache) and retries the export. Set ``BROWSER_PATH``
  to reuse an existing browser, run ``plotly_get_chrome`` to provision ahead of
  time, or set ``NEGMAS_AUTO_INSTALL_CHROME=0`` to disable the auto-download and
  get a clear actionable error instead.

**Bug Fixes:**

* [fix] ``cartesian_tournament`` now treats a negotiation timeout as a
  no-agreement (reserved-value) outcome rather than an error: timed-out runs are
  flagged ``timedout`` with ``has_error == 0`` and no agreement, so they no
  longer pollute error statistics.

* [fix] ``make_scores``/``combine_tournaments`` no longer crash on reloaded
  tournament details: list-valued columns that come back as JSON strings or
  numpy arrays (after a parquet/csv round-trip) are parsed robustly, and
  ``_parse_list_value`` no longer raises on array-like inputs.

* [fix] Saving tournament results to parquet no longer crashes on agent/object
  columns.

* [fix] Scenario loading skips hidden ``._*.yml`` sidecar files (macOS
  AppleDouble resource forks) that are not valid YAML.

* [fix] ``AffineUtilityFunction.normalize_for`` can now normalize ufuns with
  negative (or negative-leaning) weights; it only refuses when the linear part
  is entirely zero (sum of *absolute* weights ~ 0).

* [fix] Inverse-ufun ``worst_in``/``best_in`` return ``None`` when no outcome
  lies in the requested utility range, instead of raising.

* [fix] Mechanisms are now picklable under stdlib ``pickle`` (spawn-based
  multiprocessing): ``defaultdict(lambda: ...)`` factories were replaced with
  named functions across ``Mechanism``, the chain mechanisms and the TAU
  mechanism.

* [fix] Tournament ``continue`` resumes instead of re-running: run identity
  hashes are now process-stable.

* [fix] Results-only ``from_records`` path flattens per-negotiator scores
  correctly.

* [fix] A final ``world_progress_callback`` now fires after every world ends.

* [fix] ``TimeoutCaller`` reclaims timed-out worker threads.

**Performance:**

* [optim] Sped up hot paths in ``SAOMechanism``.

**Tests / CI:**

* [test] Plots are never displayed during tests: a root ``conftest.py`` forces a
  non-interactive matplotlib backend and neutralizes ``plotly`` ``show`` for the
  whole session. ``plot(show=True)`` in an assert-failure message used to open a
  browser tab and block a headless CI runner for hours; failures now surface
  immediately.

* [test] ``test_can_normalize_affine_and_linear_ufun`` expects a ``ValueError``
  only when all weights are ~ 0, matching the new normalization behavior.

**Chores:**

* [docs] Documented ``external_timeout``/``max_tasks_per_worker`` for
  tournaments.

Release 0.15.5
--------------

**Bug Fixes:**

* [fix] Resolve indefinite hang in parallel tournaments on Python 3.11+:

  - Setting ``MAX_TASKS_PER_CHILD = None`` in ``negmas.tournaments.tournaments``
    and ``negmas.tournaments.neg.simple.cartesian`` disables ``ProcessPoolExecutor``
    worker recycling, eliminating a deadlock where the executor's management
    thread races with the main thread while it is blocked in ``as_completed``.
  - Both ``tournament`` (PR #91) and ``cartesian_tournament`` are fixed.

* [fix] Handle ``ufun`` calculation failures gracefully in
  ``full_trace_with_utils``.

* [fix] Make ``run_with_timeout.sh`` executable for CI.

**Refactors:**

* [refactor] Centralize parallel/serial execution helpers in
  ``negmas.helpers.parallel``:

  - New module exposes ``MAX_TASKS_PER_CHILD``, ``TERMINATION_WAIT_TIME``,
    ``resolve_cpus``, ``parse_parallelism``, ``make_process_executor``,
    ``kill_future_process``, ``run_parallel_tasks``, and ``run_serial_tasks``.
  - ``negmas.tournaments.tournaments`` and
    ``negmas.tournaments.neg.simple.cartesian`` now share the same
    ``ProcessPoolExecutor`` configuration and ``as_completed`` driver.
  - Behaviour (success path, timeout, broken-pool, generic-exception
    handling, worker termination) is preserved; only worker-recycling
    semantics change.

**Chores:**

* [chore] Sync ``uv.lock`` with version bump; drop ``ppc64le`` cryptography
  wheels.

* [docs] Add ``CLAUDE.md``/``AGENTS.md`` guidance for agent-assisted
  development.

Release 0.15.4
--------------

**Breaking Changes:**

* [refactor] Remove ``Dissociated`` notification from preferences lifecycle:

  - The ``on_preferences_changed([Dissociated])`` callback is no longer sent when a negotiator leaves
  - The ``Dissociated`` enum value is kept in ``PreferencesChangeType`` for backward compatibility but is never sent
  - Removed Dissociated handling from offering policies (CABOfferingPolicy, WAROfferingPolicy, OfferBest, OfferTop)
  - Updated documentation to reflect the simplified lifecycle

Release 0.15.3 (Hotfix)
-----------------------

**Bug Fixes:**

* [fix] Fix ``on_preferences_changed([Initialization])`` being called twice for negotiators:

  - The ``Initialization`` callback is now guaranteed to be called exactly once per negotiation
  - Called ALWAYS before ``on_negotiation_start()``, regardless of when preferences were set
  - If the same preferences would trigger a duplicate call, a warning is issued and the duplicate is ignored
  - Fixed ``TimeBasedOfferingPolicy`` and other offering policies to handle ``Dissociated`` change type properly
  - Added ``_initialized_pref_id`` tracking to prevent duplicate initialization calls
  - Updated documentation with clear callback order guarantees

Release 0.15.2
--------------

**New Features:**

* [feature] Add ``negotiator_types`` and ``negotiator_params`` support to ``MetaNegotiator`` classes:

  - ``MetaNegotiator`` and all subclasses now accept either:

    - ``negotiators``: Iterable of pre-instantiated ``Negotiator`` instances (existing behavior)
    - ``negotiator_types``: Iterable of ``Negotiator`` types to instantiate automatically
    - ``negotiator_params``: Optional iterable of parameter dicts for each negotiator type

  - Parameters are mutually exclusive: use either ``negotiators`` OR ``negotiator_types``
  - When using ``negotiator_types``, ``negotiator_params`` can optionally provide initialization parameters
  - Length of ``negotiator_params`` must match length of ``negotiator_types`` if provided
  - Proper validation with clear error messages for invalid parameter combinations
  - Applies to all meta-negotiator classes:

    - ``MetaNegotiator`` (base class)
    - ``GBMetaNegotiator`` (GB protocol)
    - ``SAOMetaNegotiator`` (SAO protocol)
    - ``SAOAggMetaNegotiator`` (SAO aggregation)
    - ``RangeMetaNegotiator`` (utility range sampling)
    - ``MeanMetaNegotiator`` (mean utility sampling)
    - ``OSMeanMetaNegotiator`` (outcome space averaging)

  - Example usage::

      # Old way (still works)
      meta = MeanMetaNegotiator(
          negotiators=[BoulwareTBNegotiator(), ConcederTBNegotiator()],
          ufun=my_ufun
      )

      # New way - simpler, no need to instantiate
      meta = MeanMetaNegotiator(
          negotiator_types=[BoulwareTBNegotiator, ConcederTBNegotiator],
          ufun=my_ufun
      )

      # With parameters
      meta = MeanMetaNegotiator(
          negotiator_types=[BoulwareTBNegotiator, ConcederTBNegotiator],
          negotiator_params=[{"name": "boulware"}, {"name": "conceder"}],
          ufun=my_ufun
      )

  - Simplifies meta-negotiator creation by eliminating the need to manually instantiate sub-negotiators
  - Backward compatible: existing code using ``negotiators`` parameter continues to work

* [feature] Add comprehensive constraint system for outcome spaces and utility functions:

  - New ``Constraint`` type (``Callable[[Outcome], bool]``) for filtering outcomes
  - Outcome space constraints: filter outcomes from ``enumerate()``, ``sample()``, ``random_outcome()``
  - Utility function constraints: return ``-inf`` for outcomes violating constraints
  - Zero performance overhead when no constraints are present
  - AND logic: all constraints must be satisfied for an outcome to be valid
  - Constraint preservation through operations (normalize, scale, shift, etc.)
  - Supports all outcome space types and utility function classes

**Bug Fixes:**

* [fix] Fix ``on_preferences_changed([Initialization])`` being called twice for negotiators:

  - The ``Initialization`` callback is now guaranteed to be called exactly once per negotiation
  - Called ALWAYS before ``on_negotiation_start()``, regardless of when preferences were set
  - If the same preferences would trigger a duplicate call, a warning is issued and the duplicate is ignored
  - Fixed ``TimeBasedOfferingPolicy`` and other offering policies to handle ``Dissociated`` change type properly
  - Added ``_initialized_pref_id`` tracking to prevent duplicate initialization calls
  - Updated documentation with clear callback order guarantees

* [fix] Replace deprecated ``pkg_resources`` with ``Path`` API for locating test data files
* [fix] Resolve tournament serialization issues with parquet and CSV files (handle StringDtype, inf/nan values)
* [fix] Update Genius warning tests to use Atlas3 negotiator for reliability

**Security Updates:**

* [security] Bump tornado from 6.5.4 to 6.5.5 (fixes DoS and cookie validation vulnerabilities)
* [security] Bump orjson from 3.11.5 to 3.11.6 (fixes recursion limit vulnerability)

**Documentation Improvements:**

* [docs] Improve ecosystem diagram readability with better SVG formatting
* [docs] Update tutorials with improved examples and formatting
* [docs] Fix plot legend positioning in negotiation visualizations:

  - Legend now placed horizontally below figure (not overlapping x-axis labels)
  - Proper spacing between legend items with readable font size
  - Vertical legend on the right for single-plot modes (only2d/no2d)

**Code Improvements:**

* [refactor] Refactor ``plot_mechanism_run`` to delegate to ``plot_offline_run``:

  - Eliminates ~100 lines of duplicated plotting code
  - Both functions now share identical legend and margin configuration
  - Added optional ``outcomes``, ``outcome_space``, and ``end_reason`` parameters to ``plot_offline_run``
  - Fixed duplicate legend bug in ``plot_offline_run`` when both 2D and offer plots are shown

**Maintenance:**

* [chore] Mark CameraB scenario as normalized in metadata

Release 0.15.1.post1
--------------------

**Documentation Improvements:**

* Fix broken code examples in documentation (15 instances across 4 files)
* Update publications list with recent research papers (2024-2025)
* Add comprehensive negmas-app GUI documentation
* Improve ecosystem diagram readability
* Fix upgrade guide section ordering
* Add ensemble negotiator behavior caveat

Release 0.15.1
--------------

**Security Updates:**

* [security] Update cryptography from 46.0.3 to 46.0.5 (fixes CVE-2026-26007)
* [security] Update pillow from 12.1.0 to 12.1.1 (fixes OOB Write vulnerability)
* [security] Update nbconvert from 7.16.6 to 7.17.0 (fixes CVE-2025-53000)

**Bug Fixes:**

* [fix] Remove contradictory assertion in ``test_agentk_perceives_time`` that expected ``relative_time`` to be ``None`` at the last negotiation step

**CI/CD Improvements:**

* [ci] Add GitHub Actions concurrency control to cancel running workflows when a new push is made to the same branch (PRs continue running)

**New Features:**

* [feature] Add stability criteria system for utility functions with fine-grained caching:

  - New ``Stability`` IntFlag enum in ``negmas.preferences.stability`` with flags:

    - ``VOLATILE`` (0): No stability guarantees (session/state dependent)
    - ``STATIONARY``: Fully stable (all flags set)
    - Individual flags: ``STABLE_MIN``, ``STABLE_MAX``, ``STABLE_ORDERING``, ``STABLE_DIFF_RATIOS``,
      ``SESSION_INDEPENDENT``, ``STATE_INDEPENDENT``, ``STABLE_RESERVED_VALUE``, ``FIXED_RESERVED_VALUE``,
      ``STABLE_RATIONAL_OUTCOMES``, ``STABLE_IRRATIONAL_OUTCOMES``
    - Compound flags: ``STABLE_SCALE`` (min + max + reserved), ``STABLE_OUTCOMES`` (rational + irrational)

  - ``Preferences`` base class now has:

    - ``stability`` property (getter/setter) accepting ``Stability | int``
    - Convenience properties: ``has_stable_min``, ``has_stable_max``, ``has_stable_ordering``, etc.
    - Methods: ``is_volatile()``, ``is_stationary()``, ``is_session_dependent()``, ``is_state_dependent()``

  - Stability-dependent caching for expensive computations:

    - ``extreme_outcomes()`` cached if: ``STABLE_ORDERING`` or ``STABLE_DIFF_RATIOS`` flag set
    - ``minmax()`` cached if: both ``STABLE_MIN`` and ``STABLE_MAX`` flags set
    - Stationary ufuns always cache; volatile ufuns never cache
    - Caching skipped when a different ``outcome_space`` parameter is provided
    - New ``clear_caches()`` method to manually clear cached values

  - ``StationaryMixin`` sets ``stability=STATIONARY``; ``VolatileUFunMixin`` sets ``stability=VOLATILE``
  - Discounted utility functions (``ExpDiscountedUFun``, ``LinDiscountedUFun``) preserve ordering and diff ratios
    (they are state-dependent but NOT volatile - discounting is a monotonic transformation)
  - ``Scenario.stability`` property returns bitwise AND of all ufun stabilities

* [feature] Add ``UtilityFunctionAdapter`` and ``UFunConstraint`` adapter classes:

  - ``UtilityFunctionAdapter``: Base class for ufuns that wrap another ufun

    - Automatically inherits stability (ANDed), outcome_space, and reserved_value from inner ufun
    - Provides ``to_stationary()``, ``to_dict()``, ``from_dict()`` methods

  - ``UFunConstraint``: Wraps a ufun and applies a constraint predicate

    - Returns ``-inf`` for outcomes that violate the constraint
    - Preserves ``STABLE_ORDERING``, ``STABLE_DIFF_RATIOS``, ``STABLE_RATIONAL_OUTCOMES``, ``STABLE_IRRATIONAL_OUTCOMES``
    - Useful for budget constraints, capacity limits, feasibility requirements

* [feature] Composite utility functions now properly compute stability:

  - ``WeightedUtilityFunction``: ANDs stability of all components, preserves ordering/diff ratios (linear)
  - ``ComplexNonlinearUtilityFunction``: ANDs stability but clears ordering/diff ratios (arbitrary function)
  - ``ProbAdapter`` and ``CrispAdapter``: Properly inherit stability from wrapped ufun

* [feature] Add ``outcome_space`` and ``best_for()`` to ``ExtendedOutcome`` for multi-offer support:

  - ``ExtendedOutcome`` now supports offering multiple outcomes via ``outcome_space`` attribute
  - When only ``outcome`` is set: represents a single offer
  - When only ``outcome_space`` is set: represents multiple acceptable offers
  - When both are set: ``outcome`` is the preferred offer, ``outcome_space`` contains all acceptable offers
  - New ``best_for(ufun)`` method returns the best outcome for a given utility function:

    - If ``outcome_space`` is None: returns the ``outcome``
    - If ``outcome_space`` is set: returns ``ufun.best(outcome_space)``

* [feature] Add ``SingletonOutcomeSpace`` and ``SingletonIssue`` for representing single outcomes:

  - ``SingletonIssue``: A ``DiscreteIssue`` subclass representing an issue with a single fixed value
  - ``SingletonOutcomeSpace``: Represents a single outcome as an outcome space
  - Created directly with ``SingletonOutcomeSpace(outcome, issue_names=None, name=None)``
  - Auto-generates issue names as ``issue00``, ``issue01``, ... if not provided
  - Inherits from ``DiscreteCartesianOutcomeSpace`` for full compatibility

* [feature] Add set operations for all outcome space types:

  - Union (``|``): ``os1 | os2`` or ``os_union(os1, os2)``
  - Intersection (``&``): ``os1 & os2`` or ``os_intersection(os1, os2)``
  - Difference (``-``): ``os1 - os2`` or ``os_difference(os1, os2)``
  - All operations return ``EnumeratingOutcomeSpace`` containing the result
  - Works across ``CartesianOutcomeSpace``, ``SingletonOutcomeSpace``, and ``EnumeratingOutcomeSpace``
  - Updated ``contains_os()`` to work across all outcome space types

* [feature] Add ``MetaNegotiator`` classes for ensemble negotiation strategies:

  - ``MetaNegotiator``: Base class that manages full ``Negotiator`` instances (vs ``Component`` objects in ``ModularNegotiator``)
  - ``GBMetaNegotiator``: For GB (General Bargaining) protocols with GB-specific callbacks
  - ``SAOMetaNegotiator``: For SAO (Stacked Alternating Offers) protocols with ``propose``/``respond`` aggregation
  - ``SAOAggMetaNegotiator``: Abstract base with aggregation methods for SAO meta-negotiators
  - ``RangeMetaNegotiator``: Samples outcomes within utility range of sub-negotiator proposals
  - ``MeanMetaNegotiator``: Samples outcomes near mean utility of sub-negotiator proposals
  - ``OSMeanMetaNegotiator``: Averages proposals in outcome space (handles numeric and categorical issues)
  - Enables ensemble strategies where multiple negotiators vote on proposals/responses
  - Supports ``share_ufun`` and ``share_nmi`` options for sub-negotiator configuration
  - Abstract methods ``aggregate_proposals()`` and ``aggregate_responses()`` for custom aggregation strategies
  - All meta-negotiators registered with ``meta`` and ``ensemble`` tags

* [feature] Add ``before_death()`` and ``cancel()`` methods to ``Component`` base class:

  - Components can now respond to negotiation termination and cancellation events
  - ``ModularNegotiator`` and ``GBModularNegotiator`` delegate these callbacks to all components

* [feature] Add ``on_partner_refused_to_propose()`` callback to ``GBNegotiator`` base class:

  - ``GBModularNegotiator`` now delegates this callback to all components

* [feature] Add ``LEAVE`` response type for negotiators to leave without ending negotiation:

  - New ``ResponseType.LEAVE`` allows a negotiator to leave a negotiation without forcing it to end
  - ``SAOMechanism`` and ``GBMechanism`` support new ``allow_negotiators_to_leave`` parameter (default ``True``):

    - If ``True``: The leaving negotiator is marked as left, others continue if 2+ remain; if fewer than 2
      remain, negotiation ends unless ``dynamic_entry=True`` (allowing new negotiators to join)
    - If ``False``: ``LEAVE`` is treated exactly like ``END_NEGOTIATION`` (breaks the negotiation)

  - Left negotiators are tracked in ``state.left_negotiators`` (a set of negotiator IDs)
  - New mechanism properties for tracking participation:

    - ``participating_negotiators``: List of negotiators who haven't left
    - ``agreement_partners``: Same as ``participating_negotiators`` (parties to any agreement)
    - ``n_participating``: Count of active negotiators

  - New negotiator callbacks for entry/exit events:

    - ``on_negotiator_left(negotiator_id, state)``: Called on remaining negotiators when one leaves
    - ``on_negotiator_entered(negotiator_id, state)``: Called on existing negotiators when a new one joins
    - ``on_negotiator_didnot_enter(negotiator_id, state)``: Called when a negotiator fails to join

  - ``on_leave(state)`` callback called on the leaving negotiator
  - Meta-negotiators (``SAOMetaNegotiator``, ``GBMetaNegotiator``) forward these callbacks to sub-negotiators
  - ``GBComponent`` base class includes new callback methods for BOA-style components
  - Enables scenarios like multi-party negotiations where participants can exit gracefully

* [feature] Add ``allow_none_with_data`` parameter to ``SAOMechanism`` for information-only messages:

  - New ``allow_none_with_data`` parameter (default ``True``) allows negotiators to send ``None`` offers
    with associated data (e.g., text messages, signaling information)
  - When enabled, ``None`` offers are allowed if any data is attached to the response
  - Accepting a ``None`` offer ends the negotiation with no agreement (graceful exit)
  - Useful for:

    - Sending information-only messages during negotiation
    - Signaling intent without committing to an offer
    - Graceful negotiation termination without explicit ``END_NEGOTIATION``

  - ``GeniusNegotiator`` handles ``None`` offers with configurable response behavior:

    - New ``none_offer_response`` parameter: ``"latest"`` (default) or ``"best"``
    - ``"latest"``: Responds with the negotiator's last offer (if available)
    - ``"best"``: Queries the Java agent for a new proposal
    - Falls back to ``"best"`` if no previous offer exists

  - New ``on_none_offer(state, source)`` method in ``GeniusNegotiator``:

    - Override this method in subclasses to customize ``None`` offer handling
    - Returns ``SAOResponse`` with the action and offer to respond with
    - Enables custom strategies like random offers, conditional responses, etc.

* [experimental] Support for negotiators joining multiple sequential negotiations:

  - Negotiators can now be reused across multiple negotiations sequentially
  - Owner lifecycle properly managed: owner is set when entering negotiation, cleared when exiting
  - New ``PreferencesChangeType`` values for lifecycle tracking:

    - ``Initialization``: Sent at the start of each negotiation (before ``on_negotiation_start``)
    - ``Dissociated``: Sent when negotiation ends and owner is cleared

  - Callback order guarantee: ``on_preferences_changed([Initialization])`` is always called
    before ``on_negotiation_start()`` for consistent initialization
  - After negotiation ends, ``_nmi`` is cleared allowing the negotiator to join another mechanism
  - **Important**: ``ufun.owner`` is only valid during an active negotiation; it is ``None``
    before negotiation starts and after it ends

**Bug Fixes:**

* [bugfix] Fix ``ModularNegotiator`` not delegating ``before_death()`` and ``cancel()`` callbacks to components
* [bugfix] Fix ``GBModularNegotiator`` not delegating ``on_partner_refused_to_propose()`` callback to components
* [bugfix] Fix plot figures not auto-sizing to fill available space
* [bugfix] Fix ``GeniusOpponentModel`` not initializing ``BaseUtilityFunction`` attributes properly
* [bugfix] Fix tournament file extension bug causing ``combine()`` to fail

**Improvements:**

* [improvement] Negotiators now use ``ExtendedOutcome.best_for(ufun)`` instead of ``.outcome``:

  - When processing ``ExtendedOutcome`` offers, negotiators now select the best outcome
    for their utility function using ``best_for(self.ufun)`` instead of just ``.outcome``
  - This enables proper handling of multi-offer scenarios where ``ExtendedOutcome``
    contains an ``outcome_space`` with multiple acceptable outcomes
  - Affects: Genius acceptance policies, TAU adapters, SAO negotiators, GB offering components
  - Falls back to ``.outcome`` when ``ufun`` is not available

**Documentation:**

* [docs] Add documentation for creating custom negotiators using composition approaches:

  - Ensemble approach using ``SAOMetaNegotiator`` for voting/switching strategies
  - BOA approach using ``BOANegotiator`` for mix-and-match components

Release 0.15.0
--------------

This release focuses on enhancing mechanism capabilities with per-negotiator limits and improving visualization.

**Key Features:**

* **Per-Negotiator Time and Step Limits**: Mechanisms now support individual time and step limits for each negotiator, enabling asymmetric negotiation scenarios where different agents have different resources.

* **Offline Negotiation Visualization**: New ``CompletedRun`` class and ``CompletedRun.plot()`` method enable visualization of completed negotiations from saved data.

* **Scenario Rotation Optimization**: New ``Scenario.rotate_ufuns()`` method and optimized tournament performance with efficient scenario statistics rotation.

* **Matplotlib Plotting Backend**: Scenarios can now be plotted using matplotlib in addition to plotly, providing more flexibility and better performance for static visualizations.

**Breaking Changes:**

* [breaking] ``Mechanism.nmi`` is now deprecated in favor of ``Mechanism.shared_nmi`` to clarify the distinction between shared and per-negotiator interfaces. Update your code:

  .. code-block:: python

     # Old (deprecated)
     mechanism.nmi

     # New (recommended)
     mechanism.shared_nmi

**New Features:**

* [feature] Add per-negotiator time and step limits to mechanisms:

  - ``Mechanism.add(negotiator, time_limit=X, n_steps=Y)`` now accepts per-negotiator limits
  - Three-tier limit system in ``NegotiatorMechanismInterface``:

    - **Shared limits** (``shared_time_limit``, ``shared_n_steps``): Apply to all negotiators
    - **Private limits** (``private_time_limit``, ``private_n_steps``): Apply to individual negotiators
    - **Effective limits** (``time_limit``, ``n_steps``): Computed as ``min(shared, private)``

  - ``Mechanism.state_for(negotiator)`` returns per-negotiator state with custom ``relative_time``
  - Each negotiator can have different time/step constraints within the same negotiation session
  - Fully backward compatible - existing code works without changes
  - Negotiators added without private limits use shared limits (default behavior)

* [feature] Add ``CompletedRun`` class for representing and persisting completed negotiation runs:

  - Encapsulates history, scenario, agreement, and statistics
  - Supports save/load with multiple storage formats
  - Can be created from ``Mechanism.to_completed_run()``
  - Includes ``plot()`` method for visualizing completed runs (equivalent to ``SAOMechanism.plot()``)

* [feature] Add ``CompletedRun.plot()`` method for visualizing completed negotiation runs:

  - Produces identical visualizations to ``SAOMechanism.plot()`` but works with saved/loaded runs
  - Requires ``history_type='full_trace'`` (use ``Mechanism.to_completed_run(source="full_trace")``)
  - Requires scenario with utility functions (load with ``load_scenario=True``)
  - Supports all plotting parameters: 2D utility space, offer timelines, distance metrics, etc.
  - Enables offline analysis and visualization of archived negotiation data

* [feature] Add ``Scenario.rotate_ufuns()`` method for efficient scenario rotation in tournaments:

  - Creates new scenario with utility functions rotated by ``n`` positions (e.g., ``(u0, u1, u2) → (u2, u0, u1)`` for ``n=1``)
  - Efficiently rotates scenario statistics without expensive recalculation
  - Optionally rotates private info entries that match ufun count via ``rotate_info`` parameter
  - Supports positive/negative rotation with modulo wrapping
  - Outcome space is preserved (shared reference, not copied)

* [feature] Add ``recalculate_stats`` parameter to ``cartesian_tournament`` for performance optimization:

  - ``recalculate_stats=False`` (default): Load stats from disk when available and use ``Scenario.rotate_ufuns()`` for efficient rotation
  - ``recalculate_stats=True`` (old behavior): Always recalculate stats for every scenario rotation
  - Provides significant speedup for tournaments with ``rotate_ufuns=True`` (1.3-2x faster)

* [feature] Add matplotlib backend support to ``Scenario.plot()``:

  - Use ``backend='matplotlib'`` or ``backend='plotly'`` (default)
  - Matplotlib backend provides optimized performance for static visualizations
  - Maintains visual consistency between both backends (colors, markers, legends)

* [feature] Add per-negotiation callbacks to ``cartesian_tournament`` for monitoring individual negotiations:

  - ``neg_start_callback``: Called at the start of each negotiation with ``(run_id, state)``
  - ``neg_progress_callback``: Called after each negotiation step with ``(run_id, state)``
  - ``neg_end_callback``: Called at the completion of each negotiation with ``(run_id, state)``
  - Callbacks work in both serial and parallel modes (local closures supported via cloudpickle)

* [feature] Add ``Scenario.normalize_ufuns()`` for normalizing utility functions to [0, 1] range
* [feature] Add ``Mechanism.to_completed_run()`` method for creating ``CompletedRun`` from mechanism state
* [feature] Add ``rational_fraction`` field to ``ScenarioInfo`` for tracking rational outcome percentages
* [feature] Add ``read_only`` property to scenario registry
* [feature] Add ``calc_standard_info()`` and ``Scenario.calc_standard_info()`` for computing standard scenario metrics:

  - Calculates: ``n_negotiators``, ``n_outcomes``, ``n_issues``, ``rational_fraction``, ``opposition_level``
  - Updates ``Scenario.info`` dict with computed metrics
  - Rational fraction: percentage of outcomes with positive utility for all parties above their reservation values
  - Opposition level: conflict measure (0=no conflict, higher=more conflict)
  - Useful for standardizing scenario metadata and analysis

* [feature] Add granular control for pareto frontier serialization in ``ScenarioStats.to_dict()``:

  - ``include_pareto_utils``: Independently control inclusion of pareto utility tuples
  - ``include_pareto_outcomes``: Independently control inclusion of pareto outcome objects
  - Both parameters override ``include_pareto_frontier`` when specified
  - Useful for space optimization when only one component is needed

* [feature] Standardized negotiation save/load format for all mechanism and tournament types:

  - ``Mechanism.save()`` now saves negotiations in a folder-based format with multiple files:

    - ``trace.{csv|csv.gz|parquet}`` - The negotiation history/trace
    - ``config.yaml`` - Mechanism configuration
    - ``outcome_stats.yaml`` - Agreement and outcome information
    - ``metadata.yaml`` - Partner info, timing, annotations
    - ``run_info.yaml`` - History type and storage format info

  - ``Mechanism.save()`` and ``Mechanism.to_completed_run()`` now accept ``source=None`` (default)
    to auto-detect the best available trace format in priority order:
    ``full_trace_with_utils`` > ``full_trace`` > ``extended_trace`` > ``trace`` > ``history``
  - ``CompletedRun.load()`` supports all formats: CSV (``.csv``), gzip (``.csv.gz``), and parquet (``.parquet``)
  - ``World._log_negotiation()`` now uses standard ``Mechanism.save()`` format for all simulations
  - ``neg_tournament`` automatically uses the new format through ``NegWorld``
  - ``cartesian_tournament`` uses same format with ``save_negotiations_as_folders`` parameter
  - Single-file format (just trace) still supported for backward compatibility
  - Enables consistent offline analysis and visualization across all tournament types

* [feature] Add ``CompletedRun.convert()`` method for converting between trace formats:

  - Supports all formats: ``full_trace_with_utils``, ``full_trace``, ``extended_trace``, ``trace``, ``history``
  - Converting to simpler formats (e.g., full_trace → trace) drops extra information
  - Converting to more detailed formats sets missing fields to None
  - Converting to ``full_trace_with_utils`` requires a scenario with utility functions:

    - Uses ``self.scenario`` if available (preserved from original run)
    - Can optionally provide an external ``scenario`` parameter
    - Computes utilities for each offer using the scenario's utility functions

**Bug Fixes:**

* [bugfix] Fix race condition in Genius bridge when starting negotiation sessions
* [bugfix] Fix ``Mechanism.nmi`` deprecation - now properly use ``shared_nmi`` throughout codebase
* [bugfix] Ensure per-negotiator ``relative_time`` is correctly passed to negotiators based on their individual limits
* [bugfix] Fix ``SAOMechanism`` not creating ``SAONMI`` instances for negotiators (fixes Genius bridge tests)
* [bugfix] Fix ``ContiguousIssue`` XML serialization to use efficient integer format
* [bugfix] Improve cross-platform path handling for Windows compatibility
* [bugfix] Fix Jupyter notebook test timeouts caused by blocking ``fig.show()`` calls
* [bugfix] Fix NaN return value in ``compare_ufuns()`` when using Kendall's tau with constant utility functions
* [bugfix] Fix ``cartesian_tournament()`` modifying input scenario objects (now deep copies scenarios)

**Documentation:**

* [docs] Add comprehensive migration guide for 0.14 → 0.15 upgrade
* [docs] Update publications list with 5 new papers (2024-2025)
* [docs] Add documentation for per-negotiator limits
* [docs] Add documentation for offline visualization with ``CompletedRun``
* [docs] Add documentation for standardized negotiation save/load format

Release 0.14.0
--------------

**Breaking Changes:**

* [breaking] Registry system refactored to use tags instead of boolean fields:

  - **MechanismInfo**: Removed ``requires_deadline`` field. Use tag ``requires-deadline`` instead.
  - **NegotiatorInfo**: Removed ``bilateral_only``, ``requires_opponent_ufun``, ``learns``, ``anac_year``,
    ``supports_uncertainty``, ``supports_discounting`` fields. Use tags instead:

    - ``bilateral_only=True`` → tag ``bilateral-only``
    - ``requires_opponent_ufun=True`` → tag ``requires-opponent-ufun``
    - ``learns=True`` → tag ``learning``
    - ``anac_year=2019`` → tag ``anac-2019``
    - ``supports_uncertainty=True`` → tag ``supports-uncertainty``
    - ``supports_discounting=True`` → tag ``supports-discounting``

  - **ScenarioInfo**: Removed ``normalized``, ``anac``, ``file``, ``format``, ``has_stats``, ``has_plot`` fields.
    Use tags instead (e.g., ``normalized``, ``anac``, ``file``, ``xml``/``json``/``yaml``, ``has-stats``, ``has-plot``).
    Added ``opposition_level: float | None`` field for numeric opposition level.

  - **Backward compatibility**: Old parameters (e.g., ``bilateral_only=True``) still accepted in ``register()``
    methods but emit deprecation warnings and are converted to tags internally.

  - **Query methods**: ``ScenarioRegistry.query()`` now supports numeric range queries for ``n_outcomes``,
    ``n_negotiators``, and ``opposition_level`` using tuples (e.g., ``n_outcomes=(100, 500)``).

* [breaking] ``cartesian_tournament`` now defaults to ``storage_optimization="space"`` and ``memory_optimization="balanced"``
  instead of ``"speed"`` for both. This change reduces disk space and memory usage by default but may affect
  code that expects specific file structures (e.g., ``results/`` folder or ``all_scores.csv``).

  To restore the old behavior, explicitly pass ``storage_optimization="speed"`` and ``memory_optimization="speed"``.

* [breaking] ``cartesian_tournament`` now saves scenario statistics to ``_stats.yaml`` instead of ``stats.json``.
  This aligns with the native ``Scenario`` format and reduces redundant file storage. ``Scenario.load_stats()``
  maintains backward compatibility by checking for both ``_stats.yaml`` (new) and ``stats.json`` (legacy).

* [breaking] Elicitation module extracted to separate package ``negmas-elicit``

**New Features:**

* [feature] Add three callbacks to ``Mechanism.run()`` and ``Mechanism.run_with_progress()``:

  - ``start_callback``: Called once at the start of negotiation with initial state
  - ``progress_callback``: Called after each negotiation step with current state
  - ``completion_callback``: Called once at the end of negotiation with final state

* [feature] Add three callbacks to ``Mechanism.runall()`` for monitoring multiple negotiations:

  - ``start_callback``: Called at the start of each mechanism with ``(negotiation_id, mechanism)``
  - ``progress_callback``: Called after each step of each mechanism with ``(negotiation_id, mechanism)``
  - ``completion_callback``: Called at the end of each mechanism with ``(negotiation_id, mechanism)``
    (renamed from ``end_callback`` for consistency)

* [feature] Add registry system for mechanisms, negotiators, and components with scenario support
* [feature] Add ``unregister()`` method to ``Registry`` and ``ScenarioRegistry`` for removing registered items
* [feature] Registry classes now guarantee that new registrations never hide existing ones:

  - ``Registry``: Same class can be registered multiple times with different names (e.g., with different parameters).
    If a name already exists, falls back to full type name or numeric suffix (``_1``, ``_2``, etc.).
    Added ``get_all_by_class()`` method to retrieve all registrations for a class.
  - ``ScenarioRegistry``: Silently returns existing registration if path already registered (one registration per resolved path)
* [feature] Enhanced registry system with source tracking and virtual negotiators:

  - ``RegistryInfo`` now has ``key``, ``source``, and ``params`` fields for unique identification and origin tracking
  - ``ScenarioInfo`` now has ``source`` field for tracking scenario origin
  - ``Registry.register()`` returns unique keys (format: ``{short_name}#{uuid8}``) enabling virtual negotiators
  - Added ``get_by_short_name()``, ``create()``, ``register_many()``, ``unregister_many()`` methods to ``Registry``
  - Added ``register_many()``, ``unregister_many()``, ``load()`` methods to ``ScenarioRegistry``
  - All decorators (``register_mechanism``, ``register_negotiator``, ``register_component``, ``register_scenario``)
    now accept ``source`` and ``params`` parameters
  - All built-in registrations now have ``source='negmas'`` for identification

* [feature] Add ``save_registry()``, ``load_registry()``, and ``clear_registry()`` functions for registry persistence:

  - Saves/loads all registries to/from JSON files (default: ``~/negmas/registry/``)
  - Supports selective save/load of mechanisms, negotiators, components, and scenarios
  - ``load_registry()`` can optionally clear existing registrations before loading
* [feature] Add ``scored_indices`` feature and ``opponents`` parameter to ``cartesian_tournament``
* [feature] Add ``storage_optimization`` parameter to ``cartesian_tournament`` to control disk space usage:

  - ``"speed"``/``"time"``/``"none"``: Keep all files (results/, all_scores.csv, details.csv, etc.)
  - ``"balanced"``: Remove results/ folder after details.csv is created
  - ``"space"``/``"max"``: Remove both results/ folder AND all_scores.csv (scores can be reconstructed from details.csv)

* [feature] Add ``memory_optimization`` parameter to ``cartesian_tournament`` to control RAM usage:

  - ``"speed"``/``"time"``/``"none"``: Keep all DataFrames in memory
  - ``"balanced"``: Keep details + final_scores + scores_summary in memory, compute scores on demand then cache
  - ``"space"``/``"max"``: Keep only final_scores + scores_summary in memory, load details/scores from disk when needed

* [feature] Add ``storage_format`` parameter to ``cartesian_tournament`` supporting ``"csv"``, ``"gzip"``, and ``"parquet"`` formats
* [feature] Add ``calc_pareto_if_missing`` option to ``ScenarioStats.from_dict()`` and ``Scenario.load_stats()`` for backward compatibility
* [feature] Add ``include_pareto_frontier`` parameter to ``Scenario.dumpas()`` for space savings
* [feature] Add ``has_pareto_frontier`` property and ``to_dict()``/``from_dict()`` methods to ``ScenarioStats``
* [feature] Refactor ``SimpleTournamentResults`` to support lazy loading from disk
* [feature] Add tournament callbacks: ``before_start_callback``, ``after_construction_callback``, ``after_end_callback``, ``progress_callback``
* [feature] Add per-negotiation callbacks to ``cartesian_tournament`` for monitoring individual negotiations in real-time:

  - ``neg_start_callback``: Called at the start of each negotiation with ``(run_id, state)``
  - ``neg_progress_callback``: Called after each negotiation step with ``(run_id, state)``
  - ``neg_end_callback``: Called at the completion of each negotiation with ``(run_id, state)``
  - Callbacks work in both serial and parallel modes (local closures supported via cloudpickle)
  - **Note:** In parallel mode, modifications to closure variables won't be visible in parent process

* [feature] Add ``Scenario.rotate_ufuns()`` method for efficient scenario rotation in tournaments:

  - Creates new scenario with utility functions rotated by ``n`` positions (e.g., ``(u0, u1, u2) → (u2, u0, u1)`` for ``n=1``)
  - Efficiently rotates scenario statistics without expensive recalculation:

    - All utility tuples (``nash_utils``, ``kalai_utils``, ``pareto_utils``, etc.) are rotated to match new ufun order
    - All outcome lists (``nash_outcomes``, ``kalai_outcomes``, etc.) remain unchanged
    - Scalar values (``opposition``) remain unchanged
    - ``utility_ranges`` list is rotated to match new positions

  - Optionally rotates private info entries that match ufun count via ``rotate_info`` parameter
  - Supports positive/negative rotation with modulo wrapping (e.g., ``n=4`` same as ``n=1`` for 3 ufuns)
  - Outcome space is preserved (shared reference, not copied)

* [feature] Add ``recalculate_stats`` parameter to ``cartesian_tournament`` for performance optimization:

  - ``recalculate_stats=False`` (default, new behavior): Load stats from disk when available and use
    ``Scenario.rotate_ufuns()`` to create rotated versions efficiently. Stats are calculated once then rotated,
    avoiding redundant expensive calculations
  - ``recalculate_stats=True`` (old behavior): Always recalculate stats for every scenario rotation
  - When ``rotate_ufuns=False``, stats are never recalculated if already present in the scenario
  - Provides significant speedup for tournaments with ``rotate_ufuns=True`` (observed 1.3-2x faster depending on scenario complexity)
  - Produces identical tournament results to old behavior, just more efficiently

* [feature] Add ``save_table()`` helper function for saving tabular data in multiple formats (CSV, gzip, Parquet)
* [feature] Add ``load_table()`` helper function for loading tabular data from multiple formats (CSV, gzip, Parquet)
* [feature] Extend ``load()`` function in ``negmas.helpers.inout`` to support ``.csv.gz`` and ``.parquet`` files
* [feature] Add ``DEFAULT_TABLE_STORAGE_FORMAT`` and ``TableStorageFormat`` to ``negmas.helpers.inout``
* [feature] Add ``CompletedRun`` class for representing and persisting completed negotiation runs:

  - Encapsulates history, scenario, agreement, and statistics
  - Supports save/load with multiple storage formats
  - Can be created from ``Mechanism.to_completed_run()``
  - Includes ``plot()`` method for visualizing completed runs (equivalent to ``SAOMechanism.plot()``)

* [feature] Add ``CompletedRun.plot()`` method for visualizing completed negotiation runs:

  - Produces identical visualizations to ``SAOMechanism.plot()`` but works with saved/loaded runs
  - Requires ``history_type='full_trace'`` (use ``Mechanism.to_completed_run(source="full_trace")``)
  - Requires scenario with utility functions (load with ``load_scenario=True``)
  - Supports all plotting parameters: 2D utility space, offer timelines, distance metrics, etc.
  - Enables offline analysis and visualization of archived negotiation data

* [feature] Add ``Mechanism.to_completed_run()`` method for creating ``CompletedRun`` from mechanism state
* [feature] Add utility function normalization by default in ``cartesian_tournament()``:

  - All utility functions are normalized to [0, 1] range before tournaments (can be disabled with ``normalize_ufuns=False``)
  - Normalization guarantees that the best outcome has utility 1.0 and the worst has utility 0.0 for each ufun independently
  - Normalization happens BEFORE saving scenarios to disk, so all saved scenarios, statistics, and figures reflect normalized utilities
  - Ensures consistent utility scales across different scenarios and negotiators
* [feature] Add ``Mechanism.save()`` method for saving negotiation results to disk:

  - ``single_file=True``: Saves trace/history as a single CSV/gzip/parquet file
  - ``single_file=False``: Creates a directory with trace, config, outcome stats, and optionally the scenario
  - Supports multiple trace sources: ``"history"``, ``"full_trace"``, ``"trace"``, ``"extended_trace"``
  - Supports storage formats: ``"csv"``, ``"gzip"``, ``"parquet"``

* [feature] Add ``storage_format`` parameter to ``World`` class for controlling table storage format
* [feature] Add ``storage_format`` parameter to ``save_stats()`` function in ``negmas.situated.save``
* [feature] Add per-negotiator time and step limits to mechanisms:

  - ``Mechanism.add(negotiator, time_limit=X, n_steps=Y)`` now accepts per-negotiator limits
  - Three-tier limit system in ``NegotiatorMechanismInterface``:

    - **Shared limits** (``shared_time_limit``, ``shared_n_steps``): Apply to all negotiators
    - **Private limits** (``private_time_limit``, ``private_n_steps``): Apply to individual negotiators
    - **Effective limits** (``time_limit``, ``n_steps``): Computed as ``min(shared, private)``

  - ``Mechanism.state_for(negotiator)`` returns per-negotiator state with custom ``relative_time``
  - Each negotiator can have different time/step constraints within the same negotiation session
  - Fully backward compatible - existing code works without changes
  - Negotiators added without private limits use shared limits (default behavior)

**Bug Fixes:**

* [bugfix] Fix ``SAOMechanism`` not creating ``SAONMI`` instances for negotiators:

  - Added ``nmi_factory=SAONMI`` parameter to ``SAOMechanism.__init__()`` super call
  - Previously created base ``NMI`` instead of ``SAONMI``, breaking ``negotiator_offers()`` method
  - Fixes Genius bridge tests: ``test_in_negotiation`` (GAC) and ``test_caudacius_caudacius``

* [bugfix] Restore missing ``MechanismState`` class that was accidentally removed
* [bugfix] Fix ``Scenario.remove_discounting()`` stats invalidation when ``recalculate_stats=False``:

  - Now sets ``self.stats = None`` when stats are not recalculated
  - Ensures stats are not incorrectly preserved with discounting removed

* [bugfix] Fix ``Scenario.remove_reserved_values()`` stats invalidation when ``recalculate_stats=False``:

  - Now always invalidates stats when ``recalculate_stats=False`` (consistent with other methods)
  - Ensures stats are not incorrectly preserved with reserved values removed

* [bugfix] Fix ``cartesian_tournament()`` modifying input scenario objects:

  - Added deep copy of scenarios before modification
  - Prevents tournament from mutating caller's scenario objects (e.g., during normalization)

* [bugfix] Fix parquet serialization of columns containing Python tuples/lists/dicts by converting to strings
* [bugfix] Fix propagating outcome space in discounted ufuns
* [bugfix] Fix scenario stats loading and caching in ``calc_extra_stats``
* [bugfix] Fix stats filename in ``dumpas`` and add tuple handling in ``convert_numpy``
* [bugfix] Fix duplicate position creation in opponent mode tournaments
* [bugfix] Fix loading scenarios by trying all folder types
* [bugfix] Fix ``ContiguousIssue`` XML serialization to use efficient integer format with ``lowerbound``/``upperbound``
  instead of expanding large ranges (e.g., 1-1,000,000) into millions of discrete items. This ensures proper
  type round-tripping through XML and improves GeniusBridge test compatibility
* [bugfix] Improve cross-platform path handling for Windows compatibility:

  - Fixed filesystem path operations in logging, world, tournaments, and tests to use ``pathlib.Path`` methods
  - Fixed string name handling in ``inout.py`` to normalize both forward/back slashes for arbitrary user-defined names
  - Added fallback for unsupported ``~user`` tilde expansion syntax in ``Path.expanduser()``
  - Ensures tests pass reliably on Windows systems

* [bugfix] Fix Jupyter notebook test timeouts caused by blocking ``fig.show()`` calls:

  - Removed ``fig.show()`` calls from tutorials 03, 04, and 06 (figures auto-display in Jupyter)
  - Added explicit ``fig`` as last line where needed to ensure figures display correctly
  - Increased ``NOTEBOOK_CELL_TIMEOUT`` from 600s to 1200s (10 min → 20 min)
  - Changed ``PLOTLY_RENDERER`` from ``'png'`` to ``'json'`` for non-blocking rendering
  - Added ``PLOTLY_KALEIDO_NO_WAIT`` and ``PLOTLY_ORCA_SERVER`` environment variables to prevent hangs

* [bugfix] Fix NaN return value in ``compare_ufuns()`` when using Kendall's tau with constant utility functions:

  - When one or both utility functions have constant utilities (all outcomes have equal utility),
    ``scipy.stats.kendalltau`` returns NaN instead of a valid correlation value
  - Now return -1.0 (anti-correlation) when ``kendalltau`` produces NaN
  - Access ``result.statistic`` directly to fix Pyright type errors
  - Prevents downstream code from propagating NaN values unexpectedly

**Documentation:**

* [docs] Add comprehensive ANAC competition documentation for 2010-2025
* [docs] Add Python-native Genius negotiators and BOA components documentation
* [docs] Update GENIUS_INFO with all ANAC agents
* [docs] Improve docstrings throughout the codebase (SAO, outcomes, preferences, negotiators, Genius)
* [docs] Add AI assistance disclosure
* [docs] Add negmas-app to ecosystem

**Other Changes:**

* [chore] Add pyarrow dependency for parquet support
* [security] Update wheel from 0.45.1 to 0.46.3 to fix CVE: Arbitrary File Permission Modification
  via Path Traversal vulnerability in wheel unpack command (high severity, Dependabot alert #9)
* [chore] Add full license text

Release 0.13.1
--------------

* [docs] Expand mechanisms documentation and remove incompatible TOC directives
* [docs] Refactor gnegotiators into module and add negotiators/components documentation

Release 0.13.0
--------------

* [feature] Add ``ExtendedOutcome`` and ``ExtendedResponseType`` for policies with text/data
* [refactor] Migrate plotting from matplotlib to plotly
* [docs] Upgrade to Furo theme for modern documentation
* [docs] Split CLI documentation into separate negmas and negotiate pages
* [docs] Improve README with quick start, architecture overview, and better examples
* [docs] Optimize RTD build by removing show-inheritance and adding mock imports
* [test] Add comprehensive BOA component verification tests
* [bugfix] Resolve plotly migration issues - legend duplication and double-display
* [bugfix] Resolve deprecation warnings in test suite
* [bugfix] Suppress Hypothesis too_slow health check in test_checkpoint

Release 0.12.0
--------------

* [license] Switch from GPL-2.0 to AGPL-3.0 for stronger copyleft protection
* [performance] Implement lazy module loading in package ``__init__.py`` reducing ``import negmas`` time from ~0.43s to ~0.002s
* [performance] Add lazy imports for heavy dependencies (scipy, pandas, networkx, matplotlib, rich, py4j, psutil, dill) throughout the codebase
* [feature] Add new utility function classes: ``GLAUtilityFunction``, ``GPAUtilityFunction``, ``PAUtilityFunction``
* [feature] Add new multi-issue value functions: ``LinearMultiFun``, ``QuadraticMultiFun``, ``BilinearMultiFun``, ``PolynomialMultiFun``, ``ProductMultiFun``
* [bugfix] Fix doctest failures in ``value_fun.py`` (int vs float return values)
* [bugfix] Fix missing ``LinearMultiFun`` import in ``gla.py``
* [docs] Fix broken documentation references
* [docs] Update copyright year to 2018-2025
* [build] Add Python 3.10 and 3.14 support

Release 0.11.3
--------------

* [feature] Adding completion_callback to runall()

Release 0.11.2
--------------

* Allow 0.11.* and 0.10.* signatures for the propose() method in SAONegotiator. You can now use any of the following signatures::

  - def propose(self, state)
  - def propose(self, state, dest)

Release 0.11.1
--------------

* added scenarios.load_scenario() to load negotiation scenarios distributed in negmas. Currently only CameraB is available.
* Documentation update

Release 0.11.0
--------------

* Freeing numpy version and passing data through
* minor: do not count None when counting types in issues
* minor: changing order of methods of controller
* Adding more negotiator accessors to controllers

  *  negotiators(self) -> dict[str, NegotiatorInfo]:
  *  unfinished_negotiators(self) -> dict[str, NegotiatorInfo]:
  *  finished_negotiators(self) -> dict[str, NegotiatorInfo]:
  *  to_start_negotiators(self) -> dict[str, NegotiatorInfo]:
  *  started_negotiators(self) -> dict[str, NegotiatorInfo]:
  *  active_negotiators(self) -> dict[str, NegotiatorInfo]:

* minor: better setting of time limits in run_session()
* Handling numpy arrays when dumping to yaml
* [bugfix] Passing python_class_identifier around
* When serializing/deserializing, not all classes were passing
* python_class_identifier which resulted in some of them always using
* [bugfix] __python_class__ which may lead to incorrect deserialization.
* Ensuring private_info is defined in mapneg
* Removing dependence on typing
* Passing extra_paths and extra_modules to deserialize and get_class
* Exporting calc_outcome_optimality from preferences.ops
* Avoid going too far when inverting a ufun
* Added passing numeric_prob to ufun generators. This allows us to generate ufun sets with outcome-spaces that are "sometimes" numeric.
* Allow passing kwargs to invert() in ufuns
* python_class_identifier in to_dict during serialization
* Using python-class-identifier everywhere
* This paramter to loading/saving functions allows the caller to change the identifier used to mark python classes in dumped files.
* Adding tau
* get_class returns None if given None
* Adding EnumeratingOutcomeSpace
* This outcome-space represents a set of outcomes with no issue structure.
* Supporting pydantic in serialization
* Compatibility with data-model-generator
* Adding intersection function to issues
* Renaming serial -> ordered in Mechanism.runall. This way it is less likely to be confused with sequential and it better represents what is happening.
* Adding ordering_fun for dynamic ordering runall
* Typing corrections
* More genius tests
* Passing a couple of tests of ufun inversion
* Github Action Updates
* Fixing testing is some Actions
* Casting conflict_level output to float
* Switching to uv
* Avoiding plotting unnecessarily in a tests
* Removing SAOCall and SAOPR from ALL_NEGOTIATORS
* Checking that all indices appear in the ordering
* Adding sequential option to Mechanism.runall()

  * You can run negotiations sequentially in runall
  * You can specify the ordering in serial runs explicitly

* Ufuns can have an invalid-value
* If the offer is not in the outcome-space and the invalid-value is not None, the invalid-value will be returned form __call__ in all ufuns formatting update
* Adding default negotiator type to all controllers
* bugfix: Adding context in controllers
* Extra copying of ufuns and private infos to avoid sharing a copy of the ufun or any private info between the negotiator and the scenario or the negotiators which can cause hard-to-find bugs
* Adding support for ANL-Agents in negotiate CLI. You can now use anl.anl2024.MissG for example as a negotiator. This will use the anl-agents package if it is installed. You can also pass --share-ufuns and --share-reserved-values to pass opponent ufuns (as in ANL 2024) to negotiators This makes it possible to run a negotiation like this:

  ```bash
  negotiate --plot -p sao -n anl.anl2024.Shochan -n anl.anl2024.AgentRenting2024 --steps=180 --share-ufuns --no-share-reserved-values
  ````

* Adding estimated_time_limit/n_steps to NMI
* Documenting private info
* Adding atomic_steps to all NMIs
* Adding history to all states. Moreover, we added extended_trace and trace to SAOP states
* Doc update: Improving upgrade guide
* feature: Adding ExtendedOutcome containing data
* Now SAO and GP negotiators can return an extended outcome from their proposal strategy which consists of an outcome and a dict with extra data. Examples include text, images, videos, arguments, etc. This is now supported for all SAOMechanism and GBMechanism(s).
* Generating ufuns with variable n_values
* Improving accuracy of inv-ufun
* Requiring final scores when complete_only
* Adding complete_only in Cartesian tournament combination
* Better loading-saving of cartesian tournaments
* Upgrading GitHub actions to avoid node 16
* Stop testing notebooks on 3.10
* Checking for NMI when filtering in controllers
* Adding timeout to all github actions
* Filtering unexpected offers before counter_all
* Adding is_clean() to controllers
* Checks that a controller has no negotiators and not internal state (i.e. it is in a blank state)
* Saving negotiation details in World
* Default to no neg-step-time-limit in World
* just-in-time filtering of ended negs to controllers
* Agent IDs and names in NMI match negotiator order
* Adding completed/done to MechanismState (= ended)
* [buffix] new_offers and dominant_outcomes init
* These were incorrectly intialized to a type list instead of an empty list.
* Adding Kalai-Smorodinsky to stats
* The current implementation is approximate
* Mechanism params saved in scenarios in tournaments
* Minor printing improvement in tournaments

Release 0.10.23
---------------

* Tournament combination in Cartesian tournaments

    * Cartesian tournaments were structured to allow for saving and loading
    * Added load/save/combine to SimpleTournamentResults
    * Added combine_tournament for combining on disk tournament results with control on copying and scenario renaming

* Adding max-tasks-per-child to all tournaments
* Supporting world-timeout in tournaments
* Do not end tournaments if a single future timesout

Release 0.10.22
---------------

* Saving repeated runs in cartesian tournaments.
* Adding sort_runs to cartesian tournaments. Passing sort_runs overrides randomize_runs and causes smaller scenarios to be negotiated first. Scenario's size is the product of the outcome-space cardinality, number of steps, and time-limits.
* Improving parallelism in cartesian tournaments:

  * Adding max-tasks-per-process
  * Adding external_timeout to cartesian tournaments. This parameter is only effective for parallel runs and enforces and external timeout on all tasks. This will avoid waiting for slow negotiators but it has the disadvantage of causing the main thread to never end. Tournaments may now need C-c to end.
* Adding _InfiniteWaiter negotiator for testing
* Accepting None for hidden_time_limit in Mechanism.

Release 0.10.21
---------------

* More exception resistance in cartesian_tournament
* Base Mechanism class now can ignore exceptions in initialization of agents
* More consistent naming of methods involving negotiators

Release 0.10.20
---------------

* Matching the behavior of Genius in relative_time.
  Originally, NegMAS used the following rule for relative_time R:

  i = 0 => R = 0

  i > 0 => R = min(1, max(t/T, (i+1)/(N+1)))

  where i is the current step, t is current time, T is time_limit, N is
  n_steps.

  After this change the special case at i=0 is removed:

  R = min(1, max(t/T, (i+1)/(N+1)))

  This matches Genius behavior exactly if we have either T=\infty or
  N=\infty.
* More info in printing in cartesian verbose
* Rounding output in cartesian verbose mode
* Printing execution time in cartesian verbose

Release 0.10.19
---------------

* Saving erred-negotiator and erred-agent in MechanismState in case of errors in SAO  and related mechanisms
* Saving details about errors (including traceback) in cartesian products (in all_scores.csv).

Release 0.10.18
---------------

* Improving the way some stats are saved in situated
* CLI improvements

  Now the "negotiate" CLI has a much better help. Try:

  >> negotiate --help

  Moreover, we added the ability to generate scenarios and save them as
  well as more control over statistics

Release 0.10.17
---------------

* correcting the way some stats are saved. Avoids both double saving of stats in some cases and not saving them at all in others

Release 0.10.16
---------------

* Avoid controller failure if a wrong ID is passed

Release 0.10.15
---------------

* Making controllers generics for typing stability
* Adding agent_names back to the NMI

Release 0.10.14
---------------
* Running bridge in slow actions
* Adding a tutorial about using the genius bridge
* Getting "negmas genius" to work as expected and adding more arguments to it
* Making negotiators generics
    * Adding conversion from GBState to SAOState even though it is not really needed. Not tested yet.
* Making mechanisms and worlds generics
* Link corrections in docs
* Getting genius_id to work for all negotiators now
* Migrating from black to ruff for formatting
* Skipping stat combination tests
* Adding plot_combined_stats and combine_stats in World
* Fixing logo path

Release 0.10.13
---------------
* Minor coloring in tournaments
* Adding plot_stats() and stat_names to World
* Always using sync-calls when debugging
* Testing hidden time limit
* Better ufun generation. negmas.preferences.generators now have two functions:
    generate_single_issue_ufuns and generate_multi_issue_ufuns. These can be
    used to generate ufuns using any generator in the GENERATOR_MAP with
    full control:
    - can control issue, outcome and ufun names
    - can control reserved values and/or rational fractions
    - can control the type: numeric/string issues and linear-additive/mapping ufuns
* MappingUFun returns -inf for non-existing outcomes
* Now mapping ufuns will return 0.0 for unknown values not None
* bugfix: fixing activity level and other stat calculation
* Adding generate_multi_issue_ufuns. This generator generates a set of ufuns for a multi-issue scenario with
    controllable pareto generators
* Adding plotting to Scenario
* doc: removing svg explicit setting

Release 0.10.12
---------------
* Adding GB to the mechanisms docs
* Saving scenario figs by default in Cartesian tournaments
* Showing inheritance graphs in docs

Release 0.10.11
---------------
* Adding TimeBasedOfferingStrategy
* bugfix: Incorrect scenario names sometimes. Caused by updating the same scenario object in multiple consecutive runs specially when running serial tournaments.
* feature: Negotiator logs in mechanisms

    - Negotiators can use self.nmi.log_info to log information in the
      mechanism that is accessible for any one who can access the mechanism.
      log_warning, log_error, log_debug, log_critical are also available.
    - Logs are stored as structured dicts that will be converted to data
      frames. IT IS NECESSARY for all logs with the same key to have the
      same EXACT keys and it is recommended for their values to have the
      same type.
    - Cartesian tournaments will now save these logs after the mechanism
      ends if any are given and logging is enabled (i.e. path is passed to
      cartesian_tournament()).

    Limitations:

       - You MUST pass a key (nid) to all log functions. If two different
         negotiators passed the same key, these logs will be combined in a
         single file. This may be too cooperative and confusing!!
       - The logs are not returned in SimpleTournamentResults. If you need
         to read the logs you must save logs to the HDD. This is by design
         because these logs may be too large and keeping them to return them
         after the tournament may consume too much memory. Currently, they
         will be deleted from memory with the mechanism.

Release 0.10.10
---------------

* bugfix: Distributing integers correctly when approximate equality is wanted
* bugfix: Caretsian tournaments not varying n_steps
* bugfix: sample_between failing on small ranges

Release 0.10.9
--------------

* Correcting the path to the genius bridge
* Adding plotting of offline runs
* Better styling of plots
* removing n_trials from generate_utility (not needed)
* Full testing of ufun generators
* Passing private_infos to cartesian tournaments
* bugfix: Private info not passed from SAONegotiator
* Supporting yaml for saving and loading domains

Release 0.10.8
--------------

* Adding exception handling and testing Cartesian Tournaments
* Adding ufun generators with controlled Pareto
* Stopping saving "stats.json" in tournaments. stats.csv contains the same information
* Allowing nash calculation without ufuns
* Exception handling in cartesian tournaments. Note that I assume that ignore_negotiator_exceptions can be passed to the mechanism class
* intin and floatin in the helpers to sample.
* Saving negotiator times in cartesian
* Adding execution_time to cartesian logs
* Finer conntrol on timing in Cartesian tournaments. Also recording negotiator times
* Adding negotiator_times to Mechanisms
* Finer control on mechanism printing
* Ignoring some typing errors
* Passing plot_params in cartesian_tournament

Release 0.10.7
--------------
* Saving path and controlling name-shortening in tournaments

Release 0.10.6
--------------
* Adding the ability to hide types in cartesian_tournament
* Name but not ID reveals type cartesian_tournament by default
* Removing neg/agent_names from NMI. Now negotiators have access to each other's ID but not name by default
* Correcting sorter negotiator

Release 0.10.5
--------------
* Minor bugfixes

Release 0.10.4
--------------
* Adding simple tournaments and testing them
* improving plotting and minor typing enhancement
* bugfix in time-based
* Reducing verbosity
* passing kwargs back to Negotitors
* Adding simple tournaments
* Fixing a pandas warning
* Renaming Scenario.agenda -> outcome_space

Release 0.10.3
--------------
* Switching to readthedocs.io
* doc update
* adding RandomAlwaysAcceptingNegotiator
* Upgrading CI tests to use python 3.12 by default
* avoid genius when calculating coverage
* Do not test notebooks before release (avoid genius)
* Empty results when a tournament has no scores

Release 0.10.2
--------------

* Adding RandomOfferGuaranteedAcceptance negotiator
* Fixing some failures in testing some genius agents
* [Snyk] Security upgrade pillow from 9.5.0 to 10.0.1
* [Snyk] Security upgrade werkzeug from 2.2.3 to 3.0.1
* [Snyk] Security upgrade pillow from 9.5.0 to 10.0.0
* fix: docs/requirements.txt to reduce vulnerabilities
* Updating tutorials, adding a tournament there
* Fixing an installation bug: hypothesis was needed to run test_situated under negmas/tests. This prevented users from running the fast set of tests after installation.
* cartesian_tournament to run a simple tournament
  - cartesian_tournament runs a simple tournament similar to Genius tournaments.
  - create_cartesian_tournament creates a simple Cartesian tournament but does not run it. To run the tournament, call run_tournament passing it the returned path from create_cartesian_tournament.
* fix: requirements-visualizer.txt to reduce vulnerabilities
* Group2 defaults to Y2015Group2 in gnegotaitors
* adding Ateamagent beside AteamAgent
* Correcting few gnegotiator names
* standardizing some gnegotiator names
* renaming ateamAgent -> AteamAgent in genius
* Adding some missing Genius negotiators to gnegotiators.py

Release 0.10.1
--------------

* various bugfixes
* Updating ginfo (Genius Information) with ANAC competition information up to the end of genius support and partial information for geniusweb years

Release 0.10.0
--------------

* removing offer from SAO's respond() method.
* allowing users to step worlds from the point of view of a set of agents ignoring simulation step boundaries and passing external actions if needed. See World.step() for details.

Release 0.9.8
-------------

* Restructuring tests
* Using Numba only with python 3.10
* Always using with when opening files
* Adding more info about anac results
* [SAO] Completely removing support for avoid_ultimatum
* [SAO] Adding fallbacks to respond() calls in SAO to support the API with and
  without source. The later API will be dropped later.
* [Preferences] Adding has_ufun to Rational to check if it has a `BaseUtilityFunction`
  as its preferences.
* [Genius] More details on errors from genius bridge
* [Genius] bugfix when starting genius negotitauions with no n-steps (sometims)
* [CLI] supporting genius negotiators in the negotiate.py cli
	Pass -n geinus.<agent-name> or genius:<agent-name>
	The agent-name can be just the full java class name, or a simplified
	version that is all lower without the word agent and without _

Release 0.9.7
-------------
* minor bugfixes

Release 0.9.6
-------------

* [python] Supporting 3.11 and dropping support for 3.8 and 3.9
* [test] Adding 3.11 to tests
* [major] Adding Generalized Bargaining Protocols
* [buffix] testing saving exceptions in SAO
* [bugfix] Avoid failure if a config folder for negmas does not exist
* [minor] avoid a warning when setting preferences explicitly
* [minor] Moving shortest_unique_names to strings.py from misc.py
* [cli] renaming the 50% column to median in scores
* [feature] Adjustable config paths. Now all paths and configs are adjustable using environement variables, a global json file or a local json file. See `negmas_config` under `negmas.config` for more details.
* [feature] Adding calculation of Kalai-points, max-welfare-points and max-relative-welfare points and making nash_points return all nash points (previously we had nash_point() which returned just one)

Release 0.9.5
-------------

* defaulting to full type name in NamedObject
* Removing a couple of warnings

Release 0.9.4
-------------

* removing dependence on tqdm and printing by rich
* using rich progressbar in run_with_progress

Release 0.9.3
-------------

* feature: added serialization to yaml and json in Scenario
* feature: adding shorten_type_field to serialize()
* feature: Adding future annotations for 3.8 compatibility   (tests)
* bugfix: resetting() controllers now kills negs.
* bugfix: Ensuring that counter_all() is called every step for SAOSyncController
* enhancement: extra check in SyncController
* enhancement: Rejects offers for unregistered negotiators
* bugfix: SAOSyncController not receiving first_proposals before counter_all
* enhancement: SAOMechanism extra assertions
* enhancement: improved type annotations
* feature: Adding ExpAspiration time curve
* feature: Adding more acceptance strategies
* enhancement: Restructuring the situated module

Release 0.9.2
-------------

* Improving caching
* Renaming modeling advanced module to models
* optimizing imports
* removing the need for extra_state()
* changing some of the core classes to use attrs
* switching to setup.cfg and adding pytoml.yml
* performance improvement and code sorting
* more basic acceptance strategies

Release 0.9.1
-------------

* caching offer in the offering strategy
* Avoids repeated calls to the offering strategy in SAOModuler if it was
  called for example by the acceptance strategy then again by the mechanism.
* Purifying protocols
* correcting info for ANAC 2014
* Implementing not for AcceptanceStrategy and adding RejectionStrategy to invert the decision of an AcceptanceStrategy
* Supporting normalized ufuns in TFT
* Added ZeroSumModel as a simple opponent model (assumes a zero-sum negotiation)
* Refactored NTFT to use this model
* Removed the unnecesasry ConcessionEstimator classes

Release 0.9.0
-------------

This is a major release and it is **not** backward compatible. Please reference
the upgrade guide at the upgrdade guide_.

.. _guide: https://negmas.readthedocs.io/en/latest/upgrade_guide.html

Some of the most important changes are:

* Introduces the `ModularNegotiator` and `Component` objects to simplify reuse of negotiation strategies through composition instead of inheritance.
* Restructures most of the code-base for readability.
* Completed the tutorial.
* Simplified several key methods.
* Introduced the `SAOModularNegotiator`, `MAPNegotiator`, `BOANegotiator` as basic modular negotiators for the SAO mechanism as well as reusable components like `AcceptanceStrategy`, and `OfferingStrategy`


Release 0.8.9
-------------

* [sao] improvement to the plot() method of SAOMechanism
* [genius] Almost complete rewriting of the genius-bridge. Now we are
  compatible with genius*bridge v0.2.0
* [genius] Renaming get_genius_agents() to get_anac_agents()
* [genius] Updating TEST_FAILING_NEGOTIATORS and adding ALL_GENIUS_NEGOTIATORS,
  ALL_BASIC_GENIUS_NEGOTIATORS to ginfo
* [core] Adding nash_point() to find the nash point of a set of ufuns (within
  the pareto frontier)
* [bugfix] plotting SAOMechanism instances with continuous Issue spaces work
  now
* [genius] Stricter GeniusNegotiator.  If strict=True is given to a
  GeniusNegotiator (or in an n_steps limited negotaition with strict not given
  at all), more tests are incorporated to make sure that the Genius agent is
  getting what it expects all the time.
* [sao] relative_time matches Genius behavior.  relative_time was equal to
  step/n_steps now it is (step+1)/(n_steps+1) This is only in the case of using
  n_steps as a limit of a mechanism.
* [tests] Extracting long genius tests out and running genius tests in CI
* [genius] Added is_installed to GeniusBridge and genius_bridge_is_installed()
* [bugfix] Handling wrong time perception in Genius agents
* [genius] Adding wxtra warnings for common timinig problems in SAO
    * A warning is now raised in either of the following cases:
        1. A mechanism is created with neither a time_limit nor n_step set
        2. A Genius agent tries to join a mechanism with both time_limit and
           n_steps set
    * We stopped using timeline.increment() inside the genius bridge and now
      pass the round number (step in negmas terms) directly from negmas.
      This should avoid any possibility of double counting
* [sao] Adding enforce_outcome_type to SAOMechanism
* [sao] Adding enforcement of issue value types SAOP
* [sao] Adding the ability to cast_outcome to Mechanism
* [genius] Adding relative_time to GeniusNegotiator which checks the time as perceived by the Genius Agent inside the JVM
* [genius] Improving the way tuple ouctomes are handled in GeniusNegotiator
* [tournament] Allowing truncated_mean in eval
* [cli] adding truncated_mean as a possible metric


Release 0.8.8
-------------

* [sao] Treating `None` as `(REJECT_OFFER, None)` in responses from counter_all()

Release 0.8.7
-------------

* [core] better normalization for random Linear*UFun
* [helpers] single_thread() context manager
* [bugfix] Partner params incorrectly passed in NegWorld

Release 0.8.6
-------------

* [core] Adding to_dict/from_dict to all ufun types
* [core] Better random LinearAdditiveUtilityFunction
* [core] better implementation of stepall and runall
* [core] implementing keep_order=False for stepall()
* [tournaments] Adding negotiation tournaments.
* [situated] shuffle_negotiations option in World
* [bugfix] SAOSyncController never loses offers

Release 0.8.5
-------------

*  [sao] Avoiding an issue with avoid-ultimatum if all agents sent None as their first offer
*  [situated] bugfix in reporting mechanism exceptions
*  [helpers] Adding one-thread mode
*  [situated] enable agent printing by default
*  [tournament] not setting log_negotiations for forced logs

Release 0.8.4
-------------

* [tournaments] udpating log_negotiations when forced to save logs
* [tournaments] saving negotiations
* [sao] bugfix AsporationController best_outcome
* [sao] avoiding repetition in trace and offers at the end
* [genius] disabling AgentTD
* [genius] disabling GeneKing
* [genius] testing only confirmed passing negotiators
* [genius] correcting some genius class names
* [testing] stronger genius testing
* [testing] shortening the time allowed for genius negotiators in tests

Release 0.8.3
-------------

* [genius] allowing the ufun of genius agents to be set anytime before negotiation start
* [core] bugfix. Type of issue value may be incorrect when exporting to xml
* formatting
* [bugfix] correcting getting partner agent names in controllers
* [elicitation] pandora unknowns sometimes were not set
* [helpers] bugfix in serialization: correctly serializing cloud pickalable objects
* [bugfix] some SAO mechanisms where timeouting without timeout set
* [genius] updating the set of tested genius agents

Release 0.8.2
-------------

* [sao] adding the ability to use sync-calls in SAOMechanism
* [situated] fixing not showing last step's conracts in draw

Release 0.8.1
-------------

*  [sao][bugfix] correctly handling unexpected timeouts (Usually Genius)
*  [minor] using warnings.warn instead or print whne appropriate
*  [sao] improving synchronous controller handling
*  [sao] correcting history storage. Avoiding repetition of the last offer sometimes
*  [core] better handling of extra state in Mechanism
*  [sao] default waiting is now 0 step and correcting times calculation
*  [tournament] [bugfix] correcting str conversion for TournamentResults
*  [sao] [bugfix] correcting storage of history in state
*  [core] Supporting python 3.9
*  [situated] bugfix when agents make exceptions (time was ignored)
*  [situated] forcing all agents not to print anything
*  [situated] forcing all agents not to print anything

Release 0.8.0
-------------

* [minor] ignoring some intentionally broken type checks
* [setup] Adding cloudpickle as a requirement for setup
* [situated] revealing all  methods of Agent in the AWI
* [genius] bugfix, forcing time_limit to be an int in genius
* [situated] Adding RunningNegotiationInfo to situated.__all__

Release 0.7.4
-------------

* [core] making the core SAONegotiator robust to missing ufuns.
* [core] allowing controllers to control the ID of negotiators
* [core] adding reset_timer to EventLogger and logging time
* [core] passing AMI to minmax [situated] reversing adapter and adapted
         names in Adapter to make sure that split(".")[-1] still gets the
         adapted name not the adapter name.
* [core] making Controller.negotiators return NegotiatorInfo
* [genius] bug fix in saving xml utils that broke the bridge
* [genius] get_genius_agents in genius.ginfo to find genius agents
* [situated] adding event logging to situated (unstable)
* [bugfix] removing color codes in log file (log.txt)
* [situated] adding more events (contracts/breaches)
* [testing] getting some genius related tests to pass
* [testing] avoiding failure on genius agents that cannot agree

Release 0.7.3
-------------

* [core] making the core SAONegotiator robust to missing ufuns.
* [core] allowing controllers to control the ID of negotiators
* [core] adding methods to find partner IDs and names
* [sao] Adding global_ufun to SAOSyncController
* [core] removing all all_contracts.csv from output keeping only contracts.csv withe full information.
* [core] Added serialization module for serializing objects in human readable format.
* [core] Added id as a parameter to all constructors of NamedObjects
* [core] dividing utilities.py into multiple modules
* This should not affect any external users.
* [core] removing an issue when deepcopying utility fucntions.
* [core] adding inverse_utility support
* [core] adding inverse ufun support
* [cli] removing unnecessry force flag
* [sao] adding allow_offering_just_rejected_offers
* [core] adding max_n_outcomes to Issue.sample
* adding parameters to mechanisms and worlds.
* [genius] improved the information on ANAC competition
* [genius] restructuring the module into a package
* [core] bugfix in LinearUtilityFunciton that calculated the weights
* incorrectly sometimes
* [genius] Adding close_gateway to GeniusBridge to close all connections
* [genius] Adding close_gateway to GeniusBridge to close all connections
* [genius] Added GeniusBridge with methods to control a bridge
* [genius] Now all GeniusNegotiator classes share the same bridge to avoid too much resource allocation but this may not be safe when running tournaments.
* [genius] compatible with bridge version 0.5
* [genius] compatible with bridge v0.3
* [genius] more exhaustive testing and resolving ending issue
* [genius] adding the skeleton to cancel unending agents
* [sao] allowing load_genius_domain to use any kwargs
* [core] adding imap to all mechanisms
* [core] Maps between issue name and index and back
* [core] Speeding issue enumeration
* [core] Enumerating faster for large outcome spaces.
* [core] Adding max_n_outcomes to functions that use outcome enumeration more consistently.
* [core] adding a warning for infinity ufun values
* [inout] bugfix a failure when reading some genius files

Release 0.6.15
--------------

* [tournaments] Default to faster tournaments
* [testing] Avoid failure on PyQT not installed
* [situated] agreement and contract validation:
  Agreement validation (is_valid_agreement) and contract validation
  (is_valis_valid_contract) are added to the World class. Using them
  a world designer can decide that an agreement (before signing) or
  a contract (after signing) is invalid and drop it so it is never
  executed. These contracts appear as 'dropped_contracts' in stats.
* [tournaments] Adding max_attempts parameter when running worlds.

Release 0.6.14
--------------

* [tournaments] Possible exclusion of competitors from dyn. non-comp.
* [tournaments] Adding dynamic non_competitors
* [situated] Allowing more return types from sign_all_contacts
* [tournaments] Avoid different stat lengths
* [situated, tournaments] Early break if time-limit is exceeded.
* [situated, tournaments] Early break if time-limit is exceeded.
* [situated, mechanisms, tournaments] Using perf_counter consistently to measure time.
* [situated,mechanisms] more robust relative time
* [setup] Removing installation of visualizer components in CI
* [tournaments] Avoid failure for empty stat files when combining tournaments
* [helpers] avoid trying to load empty files
* [tournament][bugfix] Error in concatenating multiple exceptions.
* [tournament][bugfix] Serial run was failing
* [situated] Avoiding relative_time > 1
* [mechanisms] Avoiding relative_time > 1
* [tournament] Saving temporary scores in tournaments by default
* [tournaments][bugfix] Tuples were causing exceptions when combining agent exceptions
* [bugfix] correcting NotImplementedError exception
* [situated] Avoid failure when returning non-iterable from sign_all_contracts
* [tournaments] better handling of continuation
* [tournament] Randomizing assigned config runs
* [tournament] adding extra exception and timing information to tournaments
* [docs] Documentation update
* [situated] Keeping details of who committed exceptions.
* [situated] For negotiation exceptions, the exception is registered for the agents
  owning all negotiators as it is not possible in World to know the
  negotiator from whom the exception originated.

Release 0.6.13
--------------

* [tournaments] defaulting to no logs or videos in tournaments.
* [base] bugfix: avoid calling parent in passthrough negotiator when it does not exist.
* [base] making PyQT optional

Release 0.6.12
--------------

* [docs] more tutorials and overview revampment
* [sao] Allowing max_wait to be passed as None defaulting to inf
* [sao] Passing the ufun to the meta-negotiator in SAOMetaNegotiatorController
* [base] unsetting the controller when killing a negotiator
* [base] setting default max_waits to infinity
* [base] defaulting to auto-kill negotiators in all controllers.py
* [base] Adding max_wait to void infinite loops with sync controllers

Release 0.6.11
--------------

* [base] removing a warning caused by passing dynamic_ufun
* [base] correctly passing ufun to all rational types
* [base] placeholder to support parallel runall in mechanism
* [base] LimitedOutcomesNegotiator does not offer what it will not accept
* [base] Bug fixes in Utilities and LimitedOutcomesNegotiator
* [performance] Caching first offers in SyncController.
* [performance] Reducing memory consumption of AspirationNegotiator
* [performance] Speeding up Mechanism.state
* [performance] Adding eval_all to UtilitityFunction to speedup multiple evaluations
* [docs] Improving the overview part of the documentation
* [docs] Documentation update
* [elicitation] Fixing documentation after renaming elicitors -> elicitation
* [elicitation] Adding AMI to elicitaition.User to know the step
* [elicitation] restructuring elicitors module and renaming it to elicitation
* [elicitation] correcting a bug in base elicitor
* [installation] Resolving an issue when blist is not installed
* [installation] Adding gif to requirements
* [installation] warn if gif generation failed
* reformatting and import optimization
* Removing eu from SAONegotiator because we have no opponent_models yet

Release 0.6.10
--------------

* [base] Refactoring to allow Negotiators, Controllers and Agents to have UFuns. Introduced the Rational type wich is a NamedObject with a ufun. Now Negotiators, Controllers, and Agents are all Rational types. This makes it easier to define ufuns for any of these objects.
  on_ufun_changed is now called immediately when the ufun is set but if an AMI is not found, the _ufun_modified flag is set and the rational object is responsible of calling on_ufun_changed after the nmi is defined. For Negotiators, this happen automatically
* [situated] Making negotiation requests with an empty output-space fail
* [testing] Correcting some testing edge casease
* [base] converting outcome_type in UtilityFunction to a property. To allow complex ufuns to set the outcome_type of their children
  recursively.
* [docs]. Using "Outocme" instead of Outcome for type hints. To avoid the nonsensical long types that were appearing in the
  documentation because Sphinx cannot find the Outcome type alias and
  rolls it to a long Union[.....] thing.
* [docs] documentation update

Release 0.6.9
-------------

- [sao] always calculating best outcome in AspirationNegotiator
- [utilities] making the calculation of utility ranges in minmax more robust
- [sao] Making SyncController default to the outcome with maximum utility in the first round instead of sending no response.
- [chain] moved to relative imports
- [negotiators] Removed the outcomes/reserved_value parameters when constructing RandomNegotiator
- [negotiators] Improvements to the implementation of Controller
- [sao] Adding SAOAspirationSingleAgreementController, SAOMetaController, SAORandomSyncController and improving the implementation of SAOSyncController and SAOSingleAgreementController
- adding more tests

Release 0.6.8
-------------

- [situated] Improving the description of partners and handling in
  request/run negotiations by having the caller being added to the
  partners list automatically if it has one item.
- adding a helper to find shortest_unique_names.
- Better adherence to the black format
- Documentation Update
- Separating configuration into config.py
- Moving CI to Github Actions
- Removing negotiation_info.csv and keeping only negotiations.csv
  Now negotiation.csv contains all the information about the negotiation
  that was scattered between it an negotiation_info.csv
- [situated] Adding the concept of a neg. group
- [bugfix] correcting the implementation of joining in
  SAOControlledNegotiator
- [negotiators] Making it possible to use the `AspirationMixin`
  for controllers.

Release 0.6.7
-------------

- Adding information about the agent in SAOState
- Preliminary GUI support
- Correcting the import of json_normalize to match
- Pandas 1.0
- Correcting the types of offers in SingleAgreement
- Documentation update (removing inherited members)

Release 0.6.6
-------------

- [tournament] Adding a string conversion to TournamentResults
- [sao] Adding SAOSingleAgreementController that is guaranteed to get
  at most one agreement only.
- [helperrs] Supporting dumping csv files in dump/load
- [situated] making _type_name add the module name to the class name
  before snake-casing it
- [situated] [bug] correcting cancellation_fraction implementation to
  take into account non-negotiated contracts

Release 0.6.5
-------------

- [helpers] making add_records more robust to input
- [bugfix] Resolving a bug in creating graphs while running a tournament

Release 0.6.4
-------------

- [situated] Cancellation fraction and Agreement fraction now consider only
  negotiated contracts

Release 0.6.3
-------------

- [situated] never fail for gif generation (just pass the exception)
- [CLI] Fixing a bug that prevented negmas tournament create from failing
  gracefully when not given a scorer/assigner/world-config or world-generator.

Release 0.6.2
-------------

- [mechanism] triggering a negotiator_exception even on negotiator exceptions
- [situated] adding a count of exceptions per agent
- [situated] counting exceptions in negotiations as exceptions by the owner agent
- [mechanism] adding mechanism abortion

Release 0.6.1
-------------

- [situated] Adding the method call to World and using it always
  when calling agents to count exceptions
- [situated] Adding n_*_exceptions to count exceptions happening in
  agents, simulation and negotiations
- [tournaments] Adding n_*_exceptions to the tournament Results
  structure (TournamentResults) reporting the number of exceptions
  that happened during the tournament from different types
- [tournament] adding more details to tournament results and andding world_stats.csv to the saved data
- [situated] handling compact world running better:
  - added a no_logs option to World that disables all logging including agent logging
  - Corrected the tournament running functions to deal correctly with worlds with no logs
- [tournament] adding path to tournament results

Release 0.6.0
-------------

- [situated] adding negotiation quotas and setting negotiator owner
- [base] adding accessor to negotiator's nmi and a setter for the owner
- [sao] removing deadlocks in SAOSyncController
- [tournament] allowing round-robin tournaments to have zero stage winners (which will resolve to one winner)
- [tournament] making median the default metric
- [base] on_negotiation_end is always sent to negotiators
- [base] Adding owner to negotiators to keep track of the agent owning a negotiator.
- [situated] Resolving a possible bug if the victims of a breach were more than one agent

Release 0.5.1
-------------

- [situated] Adding graph construction and drawing
- [situated] renaming contracts in TimeInAgreement to contracts_per_step to avoid name clashes
- [situated] Adding fine control for when are contracts to be signed relative to different main events during the simulation
- [situated] adding basic support for partial contract signature (contracts that are signed by some of the partners are now treated as unsigned until the rest of the partners sign them).
- [situated] changing signatures into a dict inside Contract objects to simplify searching them

Release 0.5.0
-------------

- [genius] adding ParsCat as a Genius Agent
- [situated] added agent specific logs to situated
- [situated] adding simulation steps after and before entity/contract execution
- [situated] adding ignore_contract to ignore contracts completely as if they were never concluded
- [siutated] adding dropped contracts to the possible contract types. Now contracts can be concluded, signed, nullified, erred, breached, executed, and dropped
- [situated] Correcting the implementation of TimeInAgreementMixin taking into account batch signing
- [situated] Added aggregate management of contract signing through sign_all_contracts and on_contracts_finalized. We still support the older sign_contract and on_contract_signed/cancelled as a fallback if sign_all_contracts and on_contracts_finalized are not overriden
- [situated] Now contract related callbacks are called even for contracts ran through run_negotaiation(s)
- [situated] added batch_signing to control whether contracts are signed one by one or in batch. Default is batch (that is different from earlier versions)
- [situated] added force_signing. If set to true, the sign_* methods are never called and all concluded negotiations are immediately considered to be signed. The callbacks on_contracts_finalized (and by extension on_contract_signed/cancelled) will still be called so code that used them will still work as expected. The main difference is in timing.
- replacing -float("inf") with float("-inf") everywhere

Release 0.4.4
-------------

- replacing -float("inf") with float("-inf") everywhere
- [core] avoid importing elicitation in the main negmas __init__
- [concurrent] renaming nested module to chain
- [documentation] improving module listing
- [concurrent] Adding a draft implementation of MultiChainMechanism with the corresponding negotiator
- [elicitors] adding a printout if blist is not available.
- [documentation] improving the structure of module documentation
- [core] Defaulting reserved_value to -inf instead of None and removing unnecessary tests that it is not None
- [core] default __call__ of UtilityFunction now raises an exception if there is an error in evaluating the utility value of an offer instead or returning None
- [core] Adding minmax and outcome_with_utility as members of UtilityFuction. Global functions of the same name are still there for backward compatibility
- [CLI] improving path management for windows environments.
- black formatting


Release 0.4.3
-------------

- [mechainsms] Allowing mechanisms to customize the AMI for each negotiator
- [concurrent] Adding ChainNegotiationMechanism as a first example of concurrent negotiation mechanisms.
- [core] avoiding an import error due to inability to compile blist in windows
- [core] removing the global mechanisms variable and using an internal _mechanism pointer in AMI instead.

Release 0.4.2
-------------

- [situated] Adding events to logging and added the main event types to the documentation of the situated module
- [situated] Do not create log folder if it is not going to be used.
- [negotiators] adding parent property to negotiator to access its controller

Release 0.4.1
-------------

- [Situated] adding accepted_negotiations and negotiation_requests to Agent (see the documentation for their use).
- [Situated] Now running_negotiations will contain both negotiations requested by the agent and negotiations accepted by it.
- [helpers] Adding microseconds to unique_name when add_time is True
- [Setup] separating requirements for elicitation and visualization to avoid an issue with compiling blist on windows machines unnecessarily if elicitation is not used.
- [core] adding is_discrete as an alias to is_countable in Issue
- [style] styling the mediated negotiators with black
- [core] resolving a bug in random generation of outcomes for issues with a single possible value
- [situated] resolving a bug that caused negotiations ran using run_negotiations() to run twice
- [core] making SAO mechanism ignore issue names by default (use tuples instead of dicts) for negotiation
- [core] allowed json dumping to work with numpy values
- [bug fix] Random Utility Function did not have a way to get a reserved value. Now it can.
- [core] Merging a pull request: Add mediated protocols
- [core] using num_outcomes instead of n_outcomes consistently when asking for n. outcomes of a set of issues
- [core] improving the robustness of Issue by testing against Integral, Real, and Number instead of int and float for interoperability with numpy
- [core] converted Issue.cardinality to a read-only property
- [core] converted Issue.values to a read-only property
- [core] improving the implementation of Issue class. It is now faster and supports Tuple[int, int] as values.
- [doc] preventing setting theme explicitly on RTD
- [doc] minor readme edit
- [doc] correcting readme type on pypi


Release 0.4.0
--------------

- Moving the SCML world to its own repository (https://github.com/yasserfarouk/scml)

Release 0.3.9
-------------

- Minor updates to documentation and requirements to avoid issues with pypi rendering and Travis-CI integration.

Release 0.3.8
-------------

- [Core][SAO] allowed AspirationNegotiator to work using sampling with infinite outcome spaces by not presorting.
- [Core][Outcome] bug fix in outcome_as_tuple to resolve an issue when the input is an iterable that is not a tuple.
- Documentation update for AspirationNegotiator

Release 0.3.7
-------------

- [Core][Tutorials] fix documentation of "Running existing negotiators"
- [Core][Utility] fixing a bug in xml() for UtilityFunction
- [Core][Documentation] adding documentation for elicitors, and modeling
- [Core][Genius] allowing Genius negotiators to be initialized using a ufun instead of files.
- [Core][Genius] Adding some built-in genius negotiators (Atlas3, AgentX, YXAgent, etc)
- [Core][Modeling] restructuring modeling into its own packages with modules for utility, strategy, acceptance and future modeling.
- [Core][Modeling] Adding regression based future modeling
- adding python 3.8 to tox
- [Core][Outcomes] adding functions to generate outcomes at a given utility, find the range of a utility function, etc
- [Core] restoring compatibility with python 3.6
- [Core][Elicitation, Modeling] Added utility elicitation and basic acceptance modeling (experimental)


Release 0.3.6
-------------

- Documentation Update.
- Adding LinearUtilityFunction as a simple way to implement linear utility functions without the need to use
  LinearAdditiveUtilityFunction.
- [Setup] Removing dash dependency to get TravisCI to work
- [Core] Correcting the implementation of the aspiration equation to match Baarslag's equation.
- updating the requirements in setup.py
- [Visualizer] Adding visualizer basic interface. Very experimental
- Adding placeholders for basic builtin entities
- [Core] basic tests of checkpoints
- [Core] adding time to info when saving a checkpoint and smaller improvments
- [Core] updating the use of is_continuous to is_countable as appropriate (bug fix)
- [Core] exposing load from helpers
- [Core] testing is_countable
- [SingleText] renaming is_acceptable to is_acceptable_as_agreement
- [Core] Sampling with or without replacement from issues with values defined by a callable now return the same result
- [Core] Allowing creator of AspirationNegotiator to pass max/min ufun values
- [Core] Adding Negotiator.ufun as an alias to Negotiator.ufun
- [Core] Allowing agreements from mechanisms to be a list of outcomes instead of one outcome
- [Core] adding current_state to MechanismState
- [Situated] [bug fix] run_negotiations was raising an exception if any partner refused to negotiation (i.e. passed a None negotiator).
- [Core][Outcomes] Adding support for issues without specified values. In this case, a callable must be given that can generate random values from the unknown issue space. Moreover, it is assumed that the issue space is uncountable (It may optionally be continuous but it will still be reported as uncountable).
- [Core] Implementing checkpoint behavior in mechanisms and worlds.
- Added checkpoint and from_checkpoint to NamedObject.
- Added CheckpointMixin in common to allow any class to automatically save checkpoints.
- [Core][Genius] Resolving a bug that prevented genius negotiators from starting.
- [SCML] converted InputOutput to a normal dataclass instead of it being frozen to simplify checkpoint implementation.
- [Core] Allow agents to run_negotiation or run_negotiations when they do not intend to participate in the negotiations.
- [Mechanisms] Adding Mechanism.runall to run several mechanisms concurrently
- [SAO] Added Waiting as a legal response in SAO mechanism
- [SAO] Added SAOSyncController which makes it easy to synchronize response in multiple negotiations
- [Situated] Correcting the implementation of run_negotiations (not yet tested)
- [SAO] adding the ability not to consider offering as acceptance. When enabled, the agent offering an outcome is not considered accepting it. It will be asked again about it if all other agents accepted it. This is a one-step free decommitment
- [Situated] exposing run_negotiation and run_negotiations in AgentWorldInterface
- [Situated] bug fix when competitor parameters are passed to a multistaged tournament
- [Situated] Avoiding an issue with competitor types that do not map directly to classes in tournament creation
- [Core][Situated] adding type-postfix to modify the name returned by type_name property in all Entities as needed. To be used to distinguish between competitors of the same type with different parameters in situated.
- [Core][Situated] using correct parameters with competitors in multistage tournaments
- [Core][Single Text] deep copying initial values to avoid overriding them.
- [Core][Common] Added results to all mechanism states which indicates after a negotiation is done, the final results. That is more general than agreement which can be a complete outcome only. A result can be a partial outcome, a list of outcomes, or even a list of issues. It is intended o be used in MechanismSequences to move from one mechanims to the next.
- added from_outcomes to create negotiation issues from outcomes
- updating nlevelscomparator mixin


Release 0.3.5
-------------

- [Core][SingleText] Adding single-text negotiation using Veto protocol
- [Core][Utilities] correcting the implementation of is_better
- [Core][Negotiators] Adding several extra honest negotiators that map functionality from the utility function. These are directly usable in mediated protocols
- bug fix: Making sure that step_time_limit is never None in the mechanism. If it is not given, it becomes -inf (the same as time_limit)
- [Core][Utilities] Adding several comparison and ranking methods to ufuns
- [Core][Event] improving the notification system by adding add_handler, remove_handler, handlers method to provide moduler notification handling.
- removing unnecessary warning when setting the ufun of a negotiator after creation but before the negotiation session is started


Release 0.3.4
-------------

- Adding NoResponsesMixin to situated to simplify development of the simplest possible agent for new worlds


Release 0.3.3
-------------

- time_limit is now set to inf instead of None to disable it
- improving handling of ultimatum avoidance
- a round of SAO now is a real round in the sense of Reyhan et al. instead of a single counteroffer
- improved handling of NO_RESPONSE option for SAO
- updates to help with generalizing tournaments
- updating dependencies to latest versions
- Bump notebook from 5.7.4 to 5.7.8 in /docs
- Bump urllib3 from 1.24.1 to 1.24.2 in /docs



Release 0.3.2
-------------

- updating dependencies to latest versions

Release 0.3.1
-------------

- [Situated] Correcting multistage tournament implementation.

Release 0.3.0
-------------
- [Situated] adding StatsMonitor and WorldMonitor classes to situated
- [Situated] adding a parameter to monitor stats of a world in real-time
- [Situated] showing ttest/kstest results in evaluation (negmas tournament commands)
- [SCML] adding total_balance to take hidden money into account for Factory objects and using it in negmas tournament and negmas scml
- [SCML] enabling --cw for collusion
- [SCML] adding hidden money to agent balance when evaluating it.
- [SCML] adding more debugging information to log.txt
- [Situated] adding multistage tournaments to tournament() function
- [Situated] adding control of the number of competitor in each world to create_tournament() and to negmas tournament create command
- [Core] avoid invalid or incomplete outcome proposals in SAOMechanism
- [Situated] adding metric parameter to evaluate_tournaments and corrsponding tournament command to control which metric is used for calculating the winner. Default is mean.
- [SCML] adding the ability to prevent CFP tampering and to ignore negotiated penalties to SCMLWorld
- [SCML] adding the possibility of ignore negotiated penalty in world simulation
- [SCML] saving bankruptcy events in stats (SCML)
- [SCML] improving bankruptcy processing
- [SCML] deep copying of parameters in collusion
- [Situated] saving extra score stats in evaluate_tournament
- [Core] avoiding a future warning in pandas
- [Situated] more printing in winners and combine commands
- [Situated] removing unnecessary balance/storage data from combine_tournament_stats
- [Situated] adding aggregate states to evaluate_tournament and negmas tournament commands
- [Situated] adding kstest
- [Situated] adding and disabling dependent t-tests to evaluate_tournament
- [Situated] adding negmas tournament combine to combine and evaluate multiple tournaments without a common root
- [Situated] avoiding an exception if combine_tournament is called with no scores
- [Situated] always save world stats in tournaments even in compact mode
- [SCML] reversing sabotage score
- [SCML] correcting factory number capping
- [SCML] more robust consumer
- [Core] avoid an exception if a ufun is not defined for a negotiator when logging
- [SCML] controlling number of colluding agents using --agents option of negmas tournament create
- [SCML] changing names of assigned worlds and multiple runs to have a unique log per world in tournament
- [SCML] controlling warnings and exception printing
- [SCML] increasing default world timeout by 50%
- [SCML] removing penalty processing from greedy
- [Core] avoid negotiation failure for negotiator exceptions
- [SCML] correcting sabotage implementation
- [CLI] adding winners subcommand to negmas tournament
- [CLI] saving all details of contracts
- [CLI] adding --steps-min and --steps-max to negmas tournament create to allow for tournaments with variable number of steps
- [CLI] removing the need to add greedy to std competition in anac 2019
- [CLI] saving log path in negmas tournament create
- [CLI] removing errroneous logs
- [CLI] enabling tournament resumption (bug fix)
- [CLI] avoiding a problem when trying to create two tournaments on the same place
- [CLI] fairer random assignment
- [CLI] more printing in negmas tournament
- [CLI] using median instead of mean for evaluating scores
- [CLI] Allowing for passing --world-config to tournament create command to change the default world settings
- [CLI] adding a print out of running competitors for verbose create_tournament
- [CLI] adding --world-config to negmas scml
- [CLI] displaying results of negmas tournament evaluate ordered by the choosen metric in the table.
- [CLI] preventing very long names
- [CLI] allowing for more configs/runs in the tournament by not trying all permutations of factory assignments.
- [CLI] adding --path to negmas tournament create
- [CLI] more printing in negmas tournament
- [CLI] reducing default n_retrials to 2
- [CLI] changing optimism from 0.0 to 0.5
- [CLI] setting reserved_value to 0.0
- [CLI] run_tournament does not call evaluate_tournament now
- [SCML] always adding greedy to std. competitions in negmas tournament
- [SCML] reducing # colluding agents to 3 by default
- [CLI] restructuring the tournament command in negmas to allow for pipelining and incremental running of tournaments.
- [SCML] adding DefaultGreedyManager to manage the behavior of default agents in the final tournament
- [CLI] avoiding overriding tournament folders if the name is repeated
- [SCML] avoiding missing reserved_value in some cases in AveragingNegotiatorUfun
- [CLI] adding the ability to control max-runs interactively to negmas tournament
- [CLI] adding the ability to use a fraction of all CPUs in tournament with parallel execution
- [SCML] exceptions in signing contracts are treated as refusal to sign them.
- [SCML] making contract execution more robust for edge cases (quantity or unit price is zero)
- [SCML] making collusion tournaments in SCML use the same number of worlds as std tournaments
- [Situated] adding ignore_contract_execution_excptions to situated and apps.scml
- [CLI] adding --raise-exceptions/ignore-exceptions to control behavior on agent exception in negmas tournament and negmas scml commands
- [SCML] adding --path to negmas scml command to add to python path
- [SCML] supporting ignore_agent_exceptions in situated and apps.scml
- [Situated] removing total timeout by default


Release 0.2.25
--------------
- [Debugging support] making negmas scml behave similar to negmas tournament worlds
- [Improved robustness] making insurance calculations robust against rounding errors.
- [Internal change with no behavioral effect] renaming pay_insurance member of InsuranceCompany to is_insured to better document its nature
- [Debugging support] adding --balance to negmas scml to control the balance


Release 0.2.24
--------------
- separating ControlledNegotiator, ControlledSAONegotiator. This speeds up all simulations at the expense
  of backward incompatibility for the undocumented Controller pattern. If you are using this pattern, you
  need to create ControlledSAONegotiator instead of SAONegotiator. If you are not using Controller or you do not know
  what that is, you probably safe and your code will just work.
- adding logging of negotiations and offers (very slow)
- preventing miners from buying in case sell CFPs are posted.
- avoiding exceptions if the simulator is used to buy/sell AFTER simulation time
- adding more stats to the output of negmas scml command
- revealing competitor_params parameters for anac2019_std/collusion/sabotage. This parameter always existed
  but was not shown in the method signature (passed as part of kwargs).

Release 0.2.23
--------------

- Avoiding backward incompatibility issue in version 0.2.23 by adding INVALID_UTILITY back to both utilities
  and apps.scml.common

Release 0.2.22
--------------

- documentation update
- unifying the INVALID_UTILITY value used by all agents/negotiators to be float("-inf")
- Added reserved_value parameter to GreedyFactoryManager that allows for control of the reserved value used
  in all its ufuns.
- enable mechanism plotting without history and improving plotting visibility
- shortening negotiator names
- printing the average number of negotiation rounds in negmas scml command
- taking care of negotiation timeout possibility in SCML simulations

Release 0.2.21
--------------

- adding avoid_free_sales parameter to NegotiatorUtility to disable checks for zero price contracts
- adding an optional parameter "partner" to _create_annotation method to create correct contract annotations
  when response_to_negotiation_request is called
- Avoiding unnecessary assertion in insurance company evaluate method
- passing a copy of CFPs to on_new_cfp and on_cfp_removal methods to avoid modifications to them by agents.

Release 0.2.20
--------------

- logging name instead of ID in different debug log messages (CFP publication, rejection to negotiate)
- bug fix that caused GreedyFactoryManagers to reject valid negotiations

Release 0.2.19
--------------

- logging CFPs
- defaulting to buying insurance in negmas scml
- bug resolution related to recently added ability to use LinearUtilityFunction created by a dict with tuple
  outcomes
- Adding force_numeric to lead_genius_*

Release 0.2.18
--------------

- minor updates


Release 0.2.17
--------------

- allowing anac2019_world to receive keyword arguments to pass to chain_world
- bug fix: enabling parameter passing to the mechanism if given implicitly in MechanismFactory()
- receiving mechanisms explicitly in SCMLWorld and any other parameters of World implicitly

Release 0.2.16
--------------

- bug fix in GreedyFactoryManager to avoid unnecessary negotiation retrials.

Release 0.2.15
--------------

- Minor bug fix to avoid exceptions on consumers with None profile.
- Small update to the README file.


Release 0.2.14
--------------

- Documentation update
- simplifying continuous integration workflow (for development)

Release 0.2.13
--------------

- Adding new callbacks to simplify factory manager development in the SCM world: on_contract_executed,
  on_contract_breached, on_inventory_change, on_production_success, on_cash_transfer
- Supporting callbacks including onUfunChanged on jnegmas for SAONegotiator
- Installing jenegmas 0.2.6 by default in negmas jengmas-setup command

Release 0.2.12
--------------

- updating run scml tutorial
- tox setting update to avoid a break in latest pip (19.1.0)
- handling an edge case with both partners committing breaches at the same
  time.
- testing reduced max-insurance setting
- resolving a bug in contract resolution when the same agent commits
  multiple money breaches on multiple contracts simultaneously.
- better assertion of correct contract execution
- resolving a bug in production that caused double counting of some
  production outputs when multiple lines are executed generating the
  same product type at the same step.
- ensuring that the storage reported through awi.state or
  simulator.storage_* are correct for the current step. That involves
  a slight change in an undocumented feature of production. In the past
  produced products were moved to the factory storage BEFORE the
  beginning of production on the next step. Now it is moved AFTER the
  END of production of the current step (the step production was
  completed). This ensures that when the factory manager reads its
  storage it reflects what it actually have at all times.
- improving printing of RunningCommandInfo and ProductionReport
- regenerating setup.py
- revealing jobs in FactoryState
- handling a bug that caused factories to have a single line sometimes.
- revealing the dict jobs in FactoryState which gives the scheduled jobs
  for each time/line
- adding always_concede option to NaiveTitForTatNegotiator
- updating insurance premium percents.
- adding more tests of NaiveTitForTatNegotiator
- removing relative_premium/premium confusion. Now evaluate_premium will
  always return a premium as a fraction of the contract total cost not
  as the full price of the insurance policy. For a contract of value 30,
  a premium of 0.1 means 3 money units not 0.1 money units.
- adding --config option to tournament and scml commands of negmas CLI
  to allow users to set default parameters in a file or using
  environment variables
- unifying the meaning of negative numbers for max_insurance_premium to
  mean never buying insuance in the scheduler, manager, and app. Now you
  have to set max_insurance_premium to inf to make the system
- enforcing argument types in negmas CLI
- Adding DEFAULT_NEGOTIATOR constant to apps.scml.common to control the
  default negotiator type used by built-agents
- making utility_function a property instead of a data member of
  negotiator
- adding on_ufun_changed() callback to Negotiator instead of relying on
  on_nofitication() [relying on on_notification still works].
- deprecating passing dynamic_ufun to constructors of all negotiators
- removing special treatment of AspirationNegotiator in miners
- modifications to the implementation of TitForTatNegotiator to make it
  more sane.
- deprecating changing the utility function directly (using
  negotiator.ufun = x) AFTER the negotiation starts. It is
  still possible to change it up to the call to join()
- adding negmas.apps.scml.DEFAULT_NEGOTIATOR to control the default negotiator used
- improved parameter settings (for internal parameters not published in the SCML document)
- speeding up ufun dumping
- formatting update
- adding ufun logging as follows:

  * World and SCMLWorld has now log_ufuns_file which if not None gives a file to log the funs into.
  * negmas tournament and scml commands receive a --log-ufuns or --no-log-ufuns to control whether
    or not to log the ufuns into the tournament/world stats directory under the name ufuns.csv

- adding a helper add_records to add records into existing csv files.


Release 0.2.11
--------------
- minor bug fix

Release 0.2.10
--------------

- adding more control to negmas tournaments:

   1. adding --factories argument to control how many factories (at least) should exist on each production
      level
   2. adding --agents argument to control how many agents per competitor to instantiate. For the anac2019std
      ttype, this will be forced to 1

- adding sabotage track and anac2019_sabotage to run it
- updating test assertions for negotiators.
- tutorial update
- completed NaiveTitForTatNegotiator implementation


Release 0.2.9
-------------

- resolving a bug in AspirationNegotiator that caused an exception for ufuns with assume_normalized
- resolving a bug in ASOMechanism that caused agreements only on boundary offers.
- using jnegmas-0.2.4 instead of jnegmas-0.2.3 in negmas jnegmas-setup command


Release 0.2.8
-------------

- adding commands to FactoryState.
- Allowing JNegMAS to use GreedyFactoryManager. To do that, the Java factory manager must inherit from
  GreedyFactoryManager and its class name must end with either GreedyFactoryManager or GFM


Release 0.2.7
-------------

- improving naming of java factory managers in log files.
- guaranteeing serial tournaments when java factory managers are involved (to be lifter later).
- adding links to the YouTube playlist in README
- adhering to Black style


Release 0.2.6
-------------

- documentation update
- setting default world runs to 100 steps
- rounding catalog prices and historical costs to money resolution
- better defaults for negmas tournaments
- adding warnings when running too many simulations.
- added version command to negmas
- corrected the way min_factories_per_level is handled during tournament config creation.
- added --factories to negmas tournament command to control the minimum number of factories per level.
- improving naming of managers and factories for debugging purposes
- forcing reveal-names when giving debug option to any negmas command
- adding short_type_name to all Entity objects for convenient printing

Release 0.2.5
-------------

- improvements to ufun representation to speedup computation
- making default factory managers slightly less risky in their behavior in long simulations and more risky
  in short ones
- adding jnegmas-setup and genius-setup commands to download and install jenegmas and genius bridge
- removing the logger mixin and replaced it with parameters to World and SCMLWorld
- added compact parameter to SCMLWorld, tournament, and world generators to reduce the memory footprint
- added --compact/--debug to the command line tools to avoid memory and log explosion setting the default to
  --compact
- improving implementation of consumer ufun for cases with negative schedule
- changing the return type of SCMLAWI.state from Factory to FactoryState to avoid modifying the original
  factory. For efficiency reasons, the profiles list is passed as it is and it is possible to modify it
  but that is forbidden by the rules of the game.
- Speeding up and correcting financial report reception.
- Making bankruptcy reporting system-wide
- avoiding execution of contracts with negative or no quantity and logging ones with zero unit price.
- documentation update
- bug fix to resolve an issue with ufun calculation for consumers in case of over consumption.
- make the default behavior of negmas command to reveal agent types in their names
- preventing agents from publishing CFPs with the ID of other agents
- documentation update
- improved Java support
- added option default_dump_extension to ~/negmas/config.json to enable changing the format of dumps from json to yaml.
  Currently json is the default. This included adding a helper function helpers.dump() to dump in the selected format
  (or overriding it by providing a file extension).
- completing compatibility with SCML description (minor change to the consumer profile)
- added two new options to negmas tournament command: anac2019std and anac2019collusion to simulate these two tracks of
  the ANAC 2019 SCML. Sabotage version will be added later.
- added two new functions in apps.scml.utils anac2019_std, anac2019_collusion to simulate these two tracks of the ANAC
  2019 SCML. Sabotage version will be added later.
- added assign_managers() method to SCMLWorld to allow post-init assignment of managers to factories.
- updating simulator documentation

Release 0.2.2
-------------

* modifications to achieve compatibility with JNegMAS 0.2.0
* removing the unnecessary ufun property in Negotiator

Release 0.2.0
-------------

* First ANAC 2019 SCML release
* compatible with JNegMAS 0.2.0

Release 0.1.45
--------------

* implemented money and inventory hiding
* added sugar methods to SCMLAWI that run execute for different commands: schedule_production, stop_production, schedule_job, hide_inventory, hide_money
* added a json file ~/negmas/config.json to store all global configs
* reading jar locations for both jnegmas and genius-bridge from config file
* completed bankruptcy and liquidation implementation.
* removed the unnecessary _world parameter from Entity
* Added parameters to the SCML world to control compensation parameters and default price for products with no catalog prices.
* Added contract nullification everywhere.
* updated documentation to show all inherited members of all classes and to show all non-private members
* Removing the bulletin-board from the public members of the AWI

Release 0.1.42
--------------

* documentation improvement
* basic bankruptcy implementation
* bug fixes

Release 0.1.40
--------------

* documentation update
* implementing bank and insurance company disable/enable switches
* implementing financial reports
* implementing checks for bankruptcy in all built-in agents in SCML
* implementing round timeout in SAOMechanism

Release 0.1.33
--------------

* Moving to Travis CI for continuous integration, ReadTheDocs for documentation and Codacy for code quality

Release 0.1.32
--------------

* Adding partial support to factory manager development using Java
* Adding annotation control to SCML world simulation disallowing factory managers from sending arbitrary information to
  co-specifics
* Removing some unnecessary dependencies
* Moving development to poetry. Now we do not keep a setup.py file and rely on poetry install

Release 0.1.3
-------------

* removing some unnecessary dependencies that may cause compilation issues

Release 0.1.2
-------------

* First public release
