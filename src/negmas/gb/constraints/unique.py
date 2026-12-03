"""Kept for backward compatibility: `UniqueOffers` is `NoRepeatedSelfOffers`."""

from __future__ import annotations

from negmas.offer_constraints import NoRepeatedSelfOffers

__all__ = ["UniqueOffers"]

UniqueOffers = NoRepeatedSelfOffers
"""Offers must never repeat (same as `negmas.offer_constraints.NoRepeatedSelfOffers`)."""
