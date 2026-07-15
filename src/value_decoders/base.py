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
    def finished(self) -> bool:
        ...

    @abstractmethod
    def value(self) -> Any:
        ...