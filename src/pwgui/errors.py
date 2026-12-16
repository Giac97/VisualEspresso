# SPDX-License-Identifier: GPL-3.0-or-later
"""Exception hierarchy. Every error raised on purpose by PWGui derives from :class:`PwguiError`.

Messages are written for users: they name the file, key or variable involved and suggest a fix.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


class PwguiError(Exception):
    """Base class for all PWGui errors."""


class ConfigError(PwguiError):
    """Invalid configuration file, key or value."""


class SchemaError(PwguiError):
    """Problem with a QE input schema (missing version, malformed definition file)."""


class StructureError(PwguiError):
    """Invalid structure (inconsistent arrays, bad species label, singular cell) or bad file."""


class PseudoError(PwguiError):
    """Missing or unreadable pseudopotential."""


class RunError(PwguiError):
    """A QE executable could not be started or failed."""


class ValidationError(PwguiError):
    """An input has error-level validation issues; they are available in :attr:`issues`."""

    def __init__(self, message: str, issues: Sequence[Any] = ()) -> None:
        super().__init__(message)
        self.issues = tuple(issues)


class WorkflowError(PwguiError):
    """A workflow that cannot be built, stored or run as described."""


class OptimadeError(PwguiError):
    """A database (OPTIMADE provider) that did not answer, refused a query or sent an entry
    PWGui cannot use. :attr:`provider` is the provider's key."""

    def __init__(self, message: str, provider: str = "") -> None:
        super().__init__(message)
        self.provider = provider
