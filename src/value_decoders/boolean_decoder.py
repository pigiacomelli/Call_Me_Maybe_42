from src.value_decoders.base import ValueDecoder


class BooleanDecoder(ValueDecoder):
    """
    Constrained decoder for JSON boolean values.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._buffer: str = ""
        self._finished: bool = False

    def valid_tokens(
        self,
        vocabulary: dict[int, str],
    ) -> set[int]:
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
        candidate = self._buffer + token_text

        if not self._is_valid_boolean_prefix(candidate):
            raise ValueError("Invalid boolean token.")

        self._buffer = candidate

    def can_finalize(self) -> bool:
        return self._is_complete_boolean(self._buffer)

    def finalize(self) -> None:
        if not self._is_complete_boolean(self._buffer):
            raise ValueError("Boolean is not complete.")
        self._finished = True

    def finished(self) -> bool:
        return self._finished

    def value(self) -> bool:
        if not self._finished:
            raise ValueError("Boolean is not complete.")

        return self._buffer == "true"

    def current_text(self) -> str:
        return self._buffer

    def _is_valid_boolean_prefix(self, text: str) -> bool:
        """
        Return True if text can still become 'true' or 'false'.
        """
        return "true".startswith(text) or "false".startswith(text)

    def _is_complete_boolean(self, text: str) -> bool:
        """
        Return True if text is a complete JSON boolean.
        """
        return text in ("true", "false")
