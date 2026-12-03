"""Offer constraints: action constraints for mechanisms whose actions carry offers.

These build on `negmas.action_constraints` and work with any mechanism that mixes in
`OfferingMechanismMixin` (`SAOMechanism` and the GB mechanisms). Such a mechanism
keeps an `OfferRecord` per negotiator, updated incrementally as offers are made and
rejected, so every check is O(1) instead of a scan of the history.

``None`` offers never violate an offer constraint.

Example:
    >>> from negmas import SAOMechanism, make_issue
    >>> from negmas.offer_constraints import NoRepeatedSelfOffers
    >>> m = SAOMechanism(
    ...     issues=[make_issue(10)],
    ...     n_steps=10,
    ...     action_constraints=[NoRepeatedSelfOffers()],
    ...     on_action_constraint_violation="none",
    ... )
    >>> m.action_constraints
    (NoRepeatedSelfOffers(on_violation=None),)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from attrs import define, field

from negmas.action_constraints import ActionConstraint

if TYPE_CHECKING:
    from negmas.mechanisms import Mechanism
    from negmas.outcomes import Outcome

__all__ = [
    "OfferRecord",
    "OfferingMechanismMixin",
    "OfferConstraint",
    "NoRepeatedSelfOffers",
    "NoRepeatedOldSelfOffers",
    "NoRepeatedRejectedSelfOffers",
    "NoRepeatedOldRejectedSelfOffers",
    "NoOfferingJustRejectedOutcome",
    "RepeatLastOfferOnly",
    "RepeatFinalOfferOnly",
    "ALL_OFFER_CONSTRAINT_TYPES",
]


@define
class OfferRecord:
    """Incremental index of one negotiator's offers, kept by the mechanism.

    Fields:

    - ``offers``: every offer the negotiator made, in order.
    - ``offered``: the set of outcomes it offered.
    - ``rejected``: the set of its outcomes that some partner rejected.
    - ``last``: its most recent offer (``None`` before the first one).
    - ``repeated``: whether it ever offered the same outcome twice in a row.
    - ``just_rejected``: the partner offer it most recently rejected.
    """

    offers: list[Outcome] = field(factory=list)
    offered: set[Outcome] = field(factory=set)
    rejected: set[Outcome] = field(factory=set)
    last: Outcome | None = None
    repeated: bool = False
    just_rejected: Outcome | None = None

    def add_offer(self, offer: Outcome) -> None:
        """Records an offer made by this negotiator."""
        if self.offers and offer == self.last:
            self.repeated = True
        self.offers.append(offer)
        self.offered.add(offer)
        self.last = offer

    def add_rejected(self, offer: Outcome) -> None:
        """Records that a partner rejected one of this negotiator's offers."""
        self.rejected.add(offer)


class OfferingMechanismMixin(ABC):
    """Mixed into mechanisms whose actions carry offers (SAO, GB).

    It keeps the per-negotiator `OfferRecord` and translates between the protocol's
    actions and offers. Protocols call `_record_offer` when an offer is put on the
    table and `_record_rejection` when an offer is rejected.
    """

    @property
    def _offer_records(self) -> dict[str, OfferRecord]:
        try:
            return self._offer_records_  # type: ignore
        except AttributeError:
            self._offer_records_: dict[str, OfferRecord] = dict()
            return self._offer_records_

    def offer_record(self, negotiator_id: str) -> OfferRecord:
        """The incremental record of the offers made by the given negotiator."""
        records = self._offer_records
        record = records.get(negotiator_id)
        if record is None:
            record = records[negotiator_id] = OfferRecord()
        return record

    @abstractmethod
    def offer_of(self, action: Any) -> Outcome | None:
        """The offer carried by an action of this protocol (``None`` if none)."""
        ...

    @abstractmethod
    def action_for_offer(self, offer: Outcome | None) -> Any:
        """The action of this protocol that makes ``offer``."""
        ...

    def offer_being_answered(self, negotiator_id: str) -> Outcome | None:
        """The partner offer that a new offer by ``negotiator_id`` would reject.

        By default the last offer this negotiator rejected. Protocols in which an offer
        answers a specific offer (e.g. SAO) override it.
        """
        return self.offer_record(negotiator_id).just_rejected

    def is_valid_offer(self, offer: Outcome | None, negotiator_id: str) -> bool:
        """Whether offering ``offer`` satisfies all the mechanism's constraints."""
        return self.is_valid_action(self.action_for_offer(offer), negotiator_id)  # type: ignore

    def _record_offer(self, negotiator_id: str, offer: Outcome | None) -> None:
        if offer is None:
            return
        self.offer_record(negotiator_id).add_offer(offer)

    def _record_rejection(
        self, proposer_id: str | None, offer: Outcome | None, rejector_id: str
    ) -> None:
        if offer is None:
            return
        self.offer_record(rejector_id).just_rejected = offer
        if proposer_id is not None and proposer_id != rejector_id:
            self.offer_record(proposer_id).add_rejected(offer)


@define
class OfferConstraint(ActionConstraint, ABC):
    """Base class of constraints on the offers carried by actions.

    Subclasses implement `check`, reading the history from
    ``mechanism.offer_record(negotiator_id)``.

    Remarks:
        - When adding a new offer constraint, add it to `ALL_OFFER_CONSTRAINT_TYPES`
          and make sure `negmas.gb.adapters.ConstrainedNegotiatorAdapter` handles it
          (``tests/core/test_offer_constraints.py`` checks both).
    """

    def __call__(self, action: Any, negotiator_id: str, mechanism: Mechanism) -> bool:
        """Checks the offer carried by ``action`` (actions with no offer pass)."""
        offer = mechanism.offer_of(action)  # type: ignore
        if offer is None:
            return True
        return self.check(offer, negotiator_id, mechanism)

    @abstractmethod
    def check(self, offer: Outcome, negotiator_id: str, mechanism: Mechanism) -> bool:
        """Returns True if ``offer`` (never ``None``) by ``negotiator_id`` is allowed."""
        ...

    def supports(self, mechanism: Mechanism) -> bool:
        """Offer constraints need a mechanism with offers."""
        return isinstance(mechanism, OfferingMechanismMixin)


@define
class NoRepeatedSelfOffers(OfferConstraint):
    """A negotiator may never offer an outcome it offered before."""

    def check(self, offer: Outcome, negotiator_id: str, mechanism: Mechanism) -> bool:
        """Returns True if the negotiator never offered ``offer`` before."""
        return offer not in mechanism.offer_record(negotiator_id).offered  # type: ignore


@define
class NoRepeatedOldSelfOffers(OfferConstraint):
    """A negotiator may repeat its most recent offer but no earlier one.

    It can hold its position but never go back to a position it left.
    """

    def check(self, offer: Outcome, negotiator_id: str, mechanism: Mechanism) -> bool:
        """Returns True if ``offer`` is new or equals the negotiator's last offer."""
        record = mechanism.offer_record(negotiator_id)  # type: ignore
        return offer == record.last or offer not in record.offered


@define
class NoRepeatedRejectedSelfOffers(OfferConstraint):
    """A negotiator may never offer an outcome of its own that a partner rejected."""

    def check(self, offer: Outcome, negotiator_id: str, mechanism: Mechanism) -> bool:
        """Returns True if no partner rejected ``offer`` from this negotiator."""
        return offer not in mechanism.offer_record(negotiator_id).rejected  # type: ignore


@define
class NoRepeatedOldRejectedSelfOffers(OfferConstraint):
    """Like `NoRepeatedRejectedSelfOffers` but the most recent offer may be repeated."""

    def check(self, offer: Outcome, negotiator_id: str, mechanism: Mechanism) -> bool:
        """Returns True if ``offer`` was never rejected or is the last offer."""
        record = mechanism.offer_record(negotiator_id)  # type: ignore
        return offer == record.last or offer not in record.rejected


@define
class NoOfferingJustRejectedOutcome(OfferConstraint):
    """A negotiator may not counter-offer the outcome it has just rejected.

    ``SAOMechanism(allow_offering_just_rejected_outcome=False)`` adds this constraint
    with ``on_violation="none"`` (the old behaviour).
    """

    def check(self, offer: Outcome, negotiator_id: str, mechanism: Mechanism) -> bool:
        """Returns True if ``offer`` is not the outcome the negotiator just rejected."""
        answered = mechanism.offer_being_answered(negotiator_id)  # type: ignore
        return answered is None or offer != answered


@define
class RepeatLastOfferOnly(OfferConstraint):
    """Offers must be new, except that the last offer may be repeated after ``n`` unique ones.

    With the default ``n`` the last offer can never be repeated (all offers unique);
    with ``n=0`` this is `NoRepeatedOldSelfOffers`.
    """

    n: int = 2**63 - 1

    def check(self, offer: Outcome, negotiator_id: str, mechanism: Mechanism) -> bool:
        """Returns True if ``offer`` is new, or is the last offer and ``n`` was reached."""
        record = mechanism.offer_record(negotiator_id)  # type: ignore
        if offer not in record.offered:
            return True
        return offer == record.last and len(record.offered) >= self.n


@define
class RepeatFinalOfferOnly(RepeatLastOfferOnly):
    """Like `RepeatLastOfferOnly` but once the last offer is repeated it is final.

    This is TAU's filtering rule: after a negotiator repeats an offer it can only keep
    repeating it.
    """

    def check(self, offer: Outcome, negotiator_id: str, mechanism: Mechanism) -> bool:
        """Returns True if ``offer`` is allowed under the final-offer rule."""
        record = mechanism.offer_record(negotiator_id)  # type: ignore
        if record.repeated:
            return offer == record.last
        return super().check(offer, negotiator_id, mechanism)


ALL_OFFER_CONSTRAINT_TYPES: tuple[type[OfferConstraint], ...] = (
    NoRepeatedSelfOffers,
    NoRepeatedOldSelfOffers,
    NoRepeatedRejectedSelfOffers,
    NoRepeatedOldRejectedSelfOffers,
    NoOfferingJustRejectedOutcome,
    RepeatLastOfferOnly,
    RepeatFinalOfferOnly,
)
"""Every concrete offer constraint shipped with negmas."""
