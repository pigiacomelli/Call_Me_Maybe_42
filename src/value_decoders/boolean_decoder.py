"""Constrain generated tokens to a valid JSON boolean."""

from src.value_decoders.base import ValueDecoder


class BooleanDecoder(ValueDecoder):
    """Decode JSON boolean values with prefix validation."""

    def __init__(self) -> None:
        """Initialize an empty boolean decoder."""
        self.reset()

    def reset(self) -> None:
        """Reset the generated text and completion state."""
        self._buffer: str = ""
        self._finished: bool = False

    def valid_tokens(
        self,
        vocabulary: dict[int, str],
    ) -> set[int]:
        """Return tokens that preserve a `true` or `false` prefix."""
        valid: set[int] = set()

        for token_id, token_text in vocabulary.items():
            candidate = self._buffer + token_text

            if self._is_valid_boolean_prefix(candidate):
                valid.add(token_id)

        return valid

    def consume(
        self,
        token_id: int,
        token_text: str,
    ) -> None:
        """Append one valid token to the boolean buffer."""
        del token_id
        candidate = self._buffer + token_text

        if not self._is_valid_boolean_prefix(candidate):
            raise ValueError("Invalid boolean token.")

        self._buffer = candidate

    def can_finalize(self) -> bool:
        """Return whether the buffer contains a complete JSON boolean."""
        return self._is_complete_boolean(self._buffer)

    def finalize(self) -> None:
        """Mark a complete boolean as finished."""
        if not self._is_complete_boolean(self._buffer):
            raise ValueError("Boolean is not complete.")
        self._finished = True

    def finished(self) -> bool:
        """Return whether the decoder has been finalized."""
        return self._finished

    def value(self) -> bool:
        """Return the finalized Python boolean."""
        if not self._finished:
            raise ValueError("Boolean is not complete.")

        return self._buffer == "true"

    def current_text(self) -> str:
        """Return the generated boolean text."""
        return self._buffer

    def _is_valid_boolean_prefix(self, text: str) -> bool:
        """Return whether text can still become `true` or `false`."""
        return "true".startswith(text) or "false".startswith(text)

    def _is_complete_boolean(self, text: str) -> bool:
        """Return whether text is a complete JSON boolean."""
        return text in ("true", "false")
