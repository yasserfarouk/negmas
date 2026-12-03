"""Adapters that wrap a negotiator and change what it does."""

from .base import *
from .nearest import *
from .tau import *
from .constrained import *

__all__ = base.__all__ + nearest.__all__ + tau.__all__ + constrained.__all__
