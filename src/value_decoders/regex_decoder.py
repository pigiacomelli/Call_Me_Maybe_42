"""Constrained decoder for regular-expression string values."""

from enum import Enum

from src.value_decoders.base import ValueDecoder


REGEX_CHARACTERS = frozenset(
    "abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789"
    r"\[](){}.*+?|^$-_=:,!/ "
)


class RegexState(Enum):
    """Possible states of a quoted regular-expression value."""

    START = 1
    INSIDE = 2
    END = 3


class RegexDecoder(ValueDecoder):
    """Generate a non-empty regex encoded as a JSON string."""

    def __init__(self) -> None:
        """Initialize an empty regular-expression decoder."""
        self.reset()

    def reset(self) -> None:
        """Reset text, completion, and state-machine state."""
        self._buffer = ""
        self._finished = False
        self._state = RegexState.START

    @staticmethod
    def _transition(
        state: RegexState,
        char: str,
    ) -> RegexState | None:
        """Return the next regex state for one character, or reject it."""
        if state == RegexState.START:
            if char == '"':
                return RegexState.INSIDE
            return None

        if state == RegexState.INSIDE:
            if char == '"':
                return RegexState.END
            if char in REGEX_CHARACTERS:
                return RegexState.INSIDE
            return None

        return None

    @staticmethod
    def _has_obvious_repetition(text: str) -> bool:
        """Reject a suffix repeated three times in succession."""
        content = text[1:]

        if content.endswith('"'):
            content = content[:-1]

        max_unit = min(16, len(content) // 3)

        for size in range(2, max_unit + 1):
            unit = content[-size:]
            if content.endswith(unit * 3):
                return True

        return False

    def _is_valid_transition(self, token_text: str) -> bool:
        """Return whether a token preserves a valid quoted regex prefix."""
        if not token_text or "\n" in token_text or "\r" in token_text:
            return False

        state = self._state

        for char in token_text:
            next_state = self._transition(state, char)

            if next_state is None:
                return False

            state = next_state

        candidate = self._buffer + token_text
        return not self._has_obvious_repetition(candidate)

    def valid_tokens(
        self,
        vocabulary: dict[int, str],
    ) -> set[int]:
        """Return tokens accepted from the current regex state."""
        if self._finished:
            return set()

        return {
            token_id
            for token_id, token_text in vocabulary.items()
            if self._is_valid_transition(token_text)
        }

    def consume(
        self,
        token_id: int,
        token_text: str,
    ) -> None:
        """Consume one token accepted by the regex state machine."""
        del token_id

        if not self._is_valid_transition(token_text):
            raise ValueError("Invalid regex token.")

        for char in token_text:
            next_state = self._transition(self._state, char)

            if next_state is None:
                raise ValueError("Invalid regex transition.")

            self._state = next_state

        self._buffer += token_text

    def _has_content(self) -> bool:
        """Return whether the quoted regex contains at least one character."""
        return len(self._buffer) > 1

    def can_finalize(self) -> bool:
        """Return whether the regex is non-empty and can be finalized."""
        return (
            self._state in {RegexState.INSIDE, RegexState.END} and self._has_content()
        )

    def finalize(self) -> None:
        """Close the regex when needed and mark it as finished."""
        if self._finished:
            return

        if not self.can_finalize():
            raise ValueError("Regex is incomplete.")

        if self._state == RegexState.INSIDE:
            self._buffer += '"'
            self._state = RegexState.END

        self._finished = True

    def finished(self) -> bool:
        """Return whether the decoder has been finalized."""
        return self._finished

    def value(self) -> str:
        """Return the finalized unquoted regular expression."""
        if not self._finished:
            raise ValueError("Regex is not complete.")

        return self._buffer[1:-1]

    def current_text(self) -> str:
        """Return the generated quoted regular-expression text."""
        return self._buffer
