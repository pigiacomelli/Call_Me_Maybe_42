from abc import ABC, abstractmethod
from typing import Any


class ValueDecoder(ABC):
    """Base class for constrained JSON value decoders."""

    @abstractmethod
    def reset(self) -> None:
        ...

    @abstractmethod
    def valid_tokens(
        self,
        vocabulary: dict[int, str],
    ) -> set[int]:
        """
        Return every token that can legally be generated next.
        """

    @abstractmethod
    def consume(
        self,
        token_id: int,
        token_text: str,
    ) -> None:
        """
        Consume one generated token.
        """
    @abstractmethod
    def current_text(self) -> str:
        """
        Return the text generated so far.
        """
    @abstractmethod
    def can_finalize(self) -> bool:
        """
        Return True if the decoder is in a valid state to be finalized.
        """

    @abstractmethod
    def finalize(self) -> None:
        """
        Mark the generation as finished.
        """

    @abstractmethod
    def finished(self) -> bool:
        """
        Return True ONLY if finalize() has been called.
        """
        ...

    @abstractmethod
    def value(self) -> Any:
        ...
