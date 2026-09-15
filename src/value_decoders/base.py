"""Define the common interface for constrained value decoders."""

from abc import ABC, abstractmethod
from typing import Any


class ValueDecoder(ABC):
    """Base class for constrained JSON value decoders."""

    @abstractmethod
    def reset(self) -> None:
        """Reset the decoder to its initial state."""
        ...

    @abstractmethod
    def valid_tokens(
        self,
        vocabulary: dict[int, str],
    ) -> set[int]:
        """Return every token that can legally be generated next."""

    @abstractmethod
    def consume(
        self,
        token_id: int,
        token_text: str,
    ) -> None:
        """Consume one generated token."""

    @abstractmethod
    def current_text(self) -> str:
        """Return the text generated so far."""

    @abstractmethod
    def can_finalize(self) -> bool:
        """Return whether the current state may be finalized."""

    @abstractmethod
    def finalize(self) -> None:
        """Mark a complete generated value as finished."""

    @abstractmethod
    def finished(self) -> bool:
        """Return whether finalization has completed."""
        ...

    @abstractmethod
    def value(self) -> Any:
        """Return the finalized Python value."""
        ...
