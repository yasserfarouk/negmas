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
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from attrs import define, field

from negmas.action_constraints import ActionConstraint

if TYPE_CHECKING:
    from negmas.mechanisms import Mechanism
    from negmas.outcomes import Outcome

__all__ = [
    "OfferRecord",
    "OfferingMechanismMixin",
    "OfferConstraint",
    "OfferGroup",
    "NoRepeatedOffersConstraint",
    "NoRepeatedSelfOffers",
    "NoRepeatedOldSelfOffers",
    "NoRepeatedSelfRejectedOffers",
    "NoRepeatedOldSelfRejectedOffers",
    "NoRepeatedOtherOffers",
    "NoRepeatedOldOtherOffers",
    "NoRepeatedOtherRejectedOffers",
    "NoRepeatedOldOtherRejectedOffers",
    "NoRepeatedAllOffers",
    "NoRepeatedOldAllOffers",
    "NoRepeatedAllRejectedOffers",
    "NoRepeatedOldAllRejectedOffers",
    "NoOfferingJustRejectedOutcome",
    "RepeatLastOfferOnly",
    "RepeatFinalOfferOnly",
    "ALL_OFFER_CONSTRAINT_TYPES",
]

OfferGroup = Literal["self", "others", "all"]
"""Whose offers a repetition check looks at: the negotiator's own, its partners', or
everyone's."""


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

    @property
    def _offered_by(self) -> dict[Outcome, set[str]]:
        try:
            return self._offered_by_  # type: ignore
        except AttributeError:
            self._offered_by_: dict[Outcome, set[str]] = dict()
            return self._offered_by_

    @property
    def _rejected_proposers(self) -> dict[Outcome, set[str]]:
        try:
            return self._rejected_proposers_  # type: ignore
        except AttributeError:
            self._rejected_proposers_: dict[Outcome, set[str]] = dict()
            return self._rejected_proposers_

    def offered_before(
        self,
        offer: Outcome,
        negotiator_id: str,
        *,
        by: OfferGroup = "self",
        old: bool = False,
        rejected: bool = False,
    ) -> bool:
        """Whether ``offer`` was offered before by the given group of negotiators.

        Args:
            offer: The outcome to look up.
            negotiator_id: The negotiator asking (defines "self" and "others").
            by: Whose offers count: ``"self"`` (``negotiator_id``'s own),
                ``"others"`` (everyone else's) or ``"all"``.
            old: Ignore an offer that is still the latest offer of the negotiator who
                made it (it is not "old" yet).
            rejected: Count only offers that some other negotiator rejected.

        Remarks:
            - Cost is proportional to the number of negotiators that offered
              ``offer`` (independent of the length of the negotiation).
        """
        if rejected and by != "self" and not old:
            # an offer rejected by making this very offer counts as rejected already
            pending = self.offer_being_rejected(negotiator_id)
            if pending is not None and pending[1] == offer:
                return True
        index = self._rejected_proposers if rejected else self._offered_by
        for proposer in index.get(offer, ()):
            if by == "self" and proposer != negotiator_id:
                continue
            if by == "others" and proposer == negotiator_id:
                continue
            if old and self.offer_record(proposer).last == offer:
                continue
            return True
        return False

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

    def offer_being_rejected(self, negotiator_id: str) -> tuple[str, Outcome] | None:
        """The ``(proposer, offer)`` that a new offer by ``negotiator_id`` rejects.

        The mechanism records that rejection only after the negotiator acts, so
        `offered_before` counts it explicitly. None by default; protocols in which an
        offer implicitly rejects a partner's offer (e.g. SAO) override it.
        """
        return None

    def is_valid_offer(self, offer: Outcome | None, negotiator_id: str) -> bool:
        """Whether offering ``offer`` satisfies all the mechanism's constraints."""
        return self.is_valid_action(self.action_for_offer(offer), negotiator_id)  # type: ignore

    def _record_offer(self, negotiator_id: str, offer: Outcome | None) -> None:
        if offer is None:
            return
        self.offer_record(negotiator_id).add_offer(offer)
        self._offered_by.setdefault(offer, set()).add(negotiator_id)

    def _record_rejection(
        self, proposer_id: str | None, offer: Outcome | None, rejector_id: str
    ) -> None:
        if offer is None:
            return
        self.offer_record(rejector_id).just_rejected = offer
        if proposer_id is not None and proposer_id != rejector_id:
            self.offer_record(proposer_id).add_rejected(offer)
            self._rejected_proposers.setdefault(offer, set()).add(proposer_id)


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
class NoRepeatedOffersConstraint(OfferConstraint):
    """Base of the constraints forbidding to repeat an earlier offer.

    Subclasses set three class variables:

    - ``by``: whose earlier offers count (``"self"``, ``"others"`` or ``"all"``).
    - ``old``: if True, an offer that is still the latest offer of the negotiator who
      made it may be repeated; only offers it moved away from are forbidden.
    - ``rejected``: if True, only offers that another negotiator rejected count.
    """

    by: ClassVar[OfferGroup] = "self"
    old: ClassVar[bool] = False
    rejected: ClassVar[bool] = False

    def check(self, offer: Outcome, negotiator_id: str, mechanism: Mechanism) -> bool:
        """Returns True if ``offer`` repeats no forbidden earlier offer."""
        return not mechanism.offered_before(  # type: ignore
            offer, negotiator_id, by=self.by, old=self.old, rejected=self.rejected
        )


@define
class NoRepeatedSelfOffers(NoRepeatedOffersConstraint):
    """A negotiator may never offer an outcome it offered before."""


@define
class NoRepeatedOldSelfOffers(NoRepeatedOffersConstraint):
    """A negotiator may repeat its most recent offer but no earlier one.

    It can hold its position but never go back to a position it left.
    """

    old: ClassVar[bool] = True


@define
class NoRepeatedSelfRejectedOffers(NoRepeatedOffersConstraint):
    """A negotiator may never offer an outcome of its own that a partner rejected."""

    rejected: ClassVar[bool] = True


@define
class NoRepeatedOldSelfRejectedOffers(NoRepeatedOffersConstraint):
    """Like `NoRepeatedSelfRejectedOffers` but the most recent offer may be repeated."""

    old: ClassVar[bool] = True
    rejected: ClassVar[bool] = True


@define
class NoRepeatedOtherOffers(NoRepeatedOffersConstraint):
    """A negotiator may never offer an outcome another negotiator offered before."""

    by: ClassVar[OfferGroup] = "others"


@define
class NoRepeatedOldOtherOffers(NoRepeatedOffersConstraint):
    """A negotiator may not offer an outcome another negotiator offered and left.

    A partner's current (latest) offer may be offered back.
    """

    by: ClassVar[OfferGroup] = "others"
    old: ClassVar[bool] = True


@define
class NoRepeatedOtherRejectedOffers(NoRepeatedOffersConstraint):
    """A negotiator may never offer another negotiator's outcome that was rejected.

    In a bilateral negotiation: it may not offer what it rejected from its partner.
    """

    by: ClassVar[OfferGroup] = "others"
    rejected: ClassVar[bool] = True


@define
class NoRepeatedOldOtherRejectedOffers(NoRepeatedOffersConstraint):
    """Like `NoRepeatedOtherRejectedOffers` but a partner's latest offer is allowed."""

    by: ClassVar[OfferGroup] = "others"
    old: ClassVar[bool] = True
    rejected: ClassVar[bool] = True


@define
class NoRepeatedAllOffers(NoRepeatedOffersConstraint):
    """No outcome may be offered twice in the negotiation, by anyone."""

    by: ClassVar[OfferGroup] = "all"


@define
class NoRepeatedOldAllOffers(NoRepeatedOffersConstraint):
    """No one may offer an outcome that someone offered and then left.

    Outcomes that are still someone's latest offer may be offered (again).
    """

    by: ClassVar[OfferGroup] = "all"
    old: ClassVar[bool] = True


@define
class NoRepeatedAllRejectedOffers(NoRepeatedOffersConstraint):
    """No one may offer an outcome that was offered by anyone and rejected."""

    by: ClassVar[OfferGroup] = "all"
    rejected: ClassVar[bool] = True


@define
class NoRepeatedOldAllRejectedOffers(NoRepeatedOffersConstraint):
    """Like `NoRepeatedAllRejectedOffers` but anyone's latest offer is allowed."""

    by: ClassVar[OfferGroup] = "all"
    old: ClassVar[bool] = True
    rejected: ClassVar[bool] = True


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
    NoRepeatedSelfRejectedOffers,
    NoRepeatedOldSelfRejectedOffers,
    NoRepeatedOtherOffers,
    NoRepeatedOldOtherOffers,
    NoRepeatedOtherRejectedOffers,
    NoRepeatedOldOtherRejectedOffers,
    NoRepeatedAllOffers,
    NoRepeatedOldAllOffers,
    NoRepeatedAllRejectedOffers,
    NoRepeatedOldAllRejectedOffers,
    NoOfferingJustRejectedOutcome,
    RepeatLastOfferOnly,
    RepeatFinalOfferOnly,
)
"""Every concrete offer constraint shipped with negmas."""
