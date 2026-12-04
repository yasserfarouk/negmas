Negotiation Mechanisms
======================

NegMAS implements several negotiation mechanisms (protocols) that govern how
negotiators interact and reach agreements. This page provides an overview of
available mechanisms and when to use each one.

Available Mechanisms
--------------------

SAO Mechanism (Stacked Alternating Offers)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The SAO mechanism is the most commonly used protocol for bilateral negotiations.
It implements the classic alternating offers protocol where negotiators take
turns proposing and responding to offers.

**Key Features:**

- Bilateral (two-party) negotiations
- Alternating offers protocol
- Supports time limits (steps or real-time)
- Rich state tracking and history

**When to Use:**

- Standard bilateral negotiations
- ANAC-style competitions
- When you need a simple, well-understood protocol

**Example:**

.. code-block:: python

    from negmas.sao import SAOMechanism
    from negmas.sao.negotiators import AspirationNegotiator
    from negmas.preferences import LinearAdditiveUtilityFunction as U
    from negmas.outcomes import make_issue

    # Create issues
    issues = [make_issue(10, "price"), make_issue(5, "quantity")]

    # Create mechanism
    mechanism = SAOMechanism(issues=issues, n_steps=100)

    # Add negotiators
    mechanism.add(AspirationNegotiator(name="buyer"), ufun=U.random(issues=issues))
    mechanism.add(AspirationNegotiator(name="seller"), ufun=U.random(issues=issues))

    # Run negotiation
    mechanism.run()

    # Check result
    print(f"Agreement: {mechanism.agreement}")

**API Reference:** :doc:`modules/sao`


GB Mechanism (General Bargaining)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The GB mechanism family provides more flexible protocols supporting various
bargaining scenarios including multi-party negotiations.

**Key Features:**

- Supports bilateral and multi-party negotiations
- Flexible response types
- Extended outcome support
- Thread-based negotiation tracking

**When to Use:**

- Multi-party negotiations
- When you need more flexible response options
- Complex negotiation scenarios

**API Reference:** :doc:`modules/gb`


ST Mechanism (Single Text)
~~~~~~~~~~~~~~~~~~~~~~~~~~

The Single Text mechanism implements a mediated negotiation protocol where
a single text (proposal) is iteratively refined based on negotiator feedback.

**Key Features:**

- Mediated negotiation
- Single proposal refined over time
- Suitable for complex multi-issue negotiations

**When to Use:**

- Mediated negotiations
- When direct offers are difficult to formulate
- Multi-party consensus building

**API Reference:** :doc:`modules/st`


MT Mechanism (Multiple Text)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Multiple Text mechanism extends the single text approach by maintaining
multiple proposals simultaneously.

**Key Features:**

- Multiple proposals tracked simultaneously
- Supports exploring different solution paths
- Good for complex negotiations

**When to Use:**

- When multiple solution paths should be explored
- Complex multi-party negotiations

**API Reference:** :doc:`modules/mt`


GA Mechanism (Genetic Algorithm)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The GA mechanism uses genetic algorithm principles for negotiation, evolving
proposals over generations.

**Key Features:**

- Evolutionary approach to finding agreements
- Population-based proposal generation
- Fitness-based selection

**When to Use:**

- Large outcome spaces
- When traditional negotiation is computationally expensive
- Exploratory negotiations

**API Reference:** :doc:`modules/ga`


Mechanism Comparison
--------------------

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Mechanism
     - Parties
     - Mediated
     - Best For
   * - SAO
     - 2
     - No
     - Standard bilateral negotiations, competitions
   * - GB
     - 2+
     - No
     - Flexible multi-party negotiations
   * - ST
     - 2+
     - Yes
     - Consensus building with mediator
   * - MT
     - 2+
     - Yes
     - Exploring multiple solution paths
   * - GA
     - 2+
     - Yes
     - Large outcome spaces, evolutionary search


Common Mechanism Features
-------------------------

All NegMAS mechanisms share common features:

**Time Limits:**

- ``n_steps``: Maximum number of negotiation rounds
- ``time_limit``: Real-time limit in seconds
- ``step_time_limit``: Time limit per step

**State Tracking:**

- Full history of offers and responses
- Current state accessible via ``mechanism.state``
- Relative time tracking (0.0 to 1.0)

**Callbacks:**

- ``on_negotiation_start``: Called when negotiation begins
- ``on_negotiation_end``: Called when negotiation ends
- ``on_round_start``/``on_round_end``: Per-round callbacks
- ``on_action_refused``: Called when the mechanism refuses an action (see below)


Action and Offer Constraints
----------------------------

A mechanism can be given any number of *action constraints*: rules every action
of every negotiator must satisfy. The generic machinery is in
``negmas.action_constraints`` (``ActionConstraint``, combinable with ``&``, ``|``
and ``~``). Mechanisms with offers (SAO and the GB family, including TAU) also
accept *offer constraints* from ``negmas.offer_constraints``:

- ``NoRepeatedSelfOffers``: never offer an outcome you offered before
- ``NoRepeatedOldSelfOffers``: you may repeat your last offer, not earlier ones
- ``NoRepeatedSelfRejectedOffers``: never re-offer an outcome of yours that was rejected
- ``NoRepeatedOldSelfRejectedOffers``: the same, except for your last offer
- ``NoRepeatedOtherOffers``, ``NoRepeatedOldOtherOffers``,
  ``NoRepeatedOtherRejectedOffers``, ``NoRepeatedOldOtherRejectedOffers``: the same
  four rules applied to the offers of the *other* negotiators (e.g. never offer what
  you rejected from a partner)
- ``NoRepeatedAllOffers``, ``NoRepeatedOldAllOffers``,
  ``NoRepeatedAllRejectedOffers``, ``NoRepeatedOldAllRejectedOffers``: the same
  four rules applied to *everyone's* offers (e.g. no outcome is ever offered twice)
- ``NoOfferingJustRejectedOutcome``: never counter-offer the outcome you are rejecting
- ``RepeatLastOfferOnly`` / ``RepeatFinalOfferOnly``: TAU's filtering rules

"Old" means an offer that is no longer the latest offer of the negotiator who made
it, so a negotiator can always hold its current position (and offer back a partner's
current offer).

When an action violates a constraint, the negotiator is told through
``on_action_refused`` and then:

- if ``action_constraint_retries`` is above zero, it is asked again (up to that
  many times);
- otherwise ``on_action_constraint_violation`` decides: ``"raise"`` (default)
  raises ``ActionConstraintViolation``, handled exactly like an exception raised
  by the negotiator (so with ``ignore_negotiator_exceptions=True`` the
  negotiation ends with an error), and ``"none"`` replaces the offer by ``None``.

A constraint's own ``on_violation`` overrides the mechanism's setting.
Constraints can be added and removed at any time with ``add_action_constraint``
and ``remove_action_constraint``, and negotiators can check an offer first with
``is_valid_offer``.

.. code-block:: python

    from negmas import AspirationNegotiator, SAOMechanism, make_issue
    from negmas.gb.adapters import ConstrainedNegotiatorAdapter
    from negmas.offer_constraints import NoRepeatedOldSelfOffers, NoRepeatedSelfOffers
    from negmas.preferences import LinearAdditiveUtilityFunction as U

    issues = [make_issue(10, "price"), make_issue(["a", "b", "c"], "type")]
    m = SAOMechanism(
        issues=issues,
        n_steps=20,
        action_constraints=[NoRepeatedSelfOffers()],
        action_constraint_retries=1,
        ignore_negotiator_exceptions=True,
    )
    for _ in range(2):
        # the adapter replaces refused offers by the nearest allowed outcome
        m.add(
            ConstrainedNegotiatorAdapter(base=AspirationNegotiator()),
            ufun=U.random(issues=issues, reserved_value=0.0),
        )
    m.add_action_constraint(NoRepeatedOldSelfOffers())
    state = m.run()
    assert not state.has_error

``ConstrainedNegotiatorAdapter`` makes any SAO negotiator respect the constraints
of its mechanism: a refused offer is replaced by the allowed outcome nearest to it
in utility (default), in the outcome space (``utility_weight=0,
outcome_weight=1``) or in any weighted mix of the two. ``TAUNegotiatorAdapter``
uses the same selector (``NearestOutcomeSelector``) for TAU's rules.


API Reference
-------------

.. toctree::
    :maxdepth: 2

    modules/sao
    modules/gb
    modules/st
    modules/mt
    modules/ga


See Also
--------

- :doc:`negotiators` - Available negotiators for each mechanism
- :doc:`components` - Modular components for building negotiators
- :doc:`tutorials/01.running_simple_negotiation` - Getting started tutorial
- :doc:`tutorials/04.develop_new_mechanism` - Creating custom mechanisms
