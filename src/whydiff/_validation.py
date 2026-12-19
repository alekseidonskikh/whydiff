"""Controlled validation details separate from the exception's full message."""

from collections.abc import Sequence


class ValidationIssue(Exception):
    def __init__(
        self,
        message: str,
        *,
        summary: str = "invalid comparison input",
        catalog_columns: Sequence[str] = (),
    ) -> None:
        super().__init__(message)
        self.summary = summary
        self.catalog_columns = tuple(catalog_columns)


class InvalidInput(ValidationIssue, ValueError):
    """An input rejected by whydiff."""


class InvalidSchema(ValidationIssue, LookupError):
    """A lookup or match rejected against the database catalog."""
