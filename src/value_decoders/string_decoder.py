"""Constrain generated tokens to a valid JSON string."""

from enum import Enum
from typing import ClassVar

from src.value_decoders.base import ValueDecoder


class StringState(Enum):
    """Represent states in the JSON-string finite-state machine."""

    START = 1
    INSIDE = 2
    ESCAPE = 3
    END = 4


class StringDecoder(ValueDecoder):
    """Decode a quoted JSON string while preserving escape validity."""

    _cached_vocabularies: ClassVar[dict[int, dict[int, str]]] = {}
    _valid_token_cache: ClassVar[dict[tuple[int, StringState], set[int]]] = {}

    def __init__(self) -> None:
        """Initialize an empty string decoder."""
        self.reset()

    def reset(self) -> None:
        """Reset text, completion, and state-machine state."""
        self._buffer: str = ""
        self._finished: bool = False
        self._state = StringState.START

    def _transition(self, state: StringState, char: str) -> StringState | None:
        """Return the next string state for one character, or reject it."""
        if state == StringState.START:
            if char == '"':
                return StringState.INSIDE
            return None
        elif state == StringState.INSIDE:
            if char == "\\":
                return StringState.ESCAPE
            if char == '"':
                return StringState.END
            return StringState.INSIDE
        elif state == StringState.ESCAPE:
            return StringState.INSIDE
        elif state == StringState.END:
            return None
        return None

    def _is_valid_transition(self, token_text: str) -> bool:
        """Return whether a token preserves a valid JSON-string prefix."""
        current_state = self._state
        for char in token_text:
            next_state = self._transition(current_state, char)
            if next_state is None:
                return False
            current_state = next_state
        return True

    def valid_tokens(
        self,
        vocabulary: dict[int, str],
    ) -> set[int]:
        """Return tokens accepted from the current string state."""
        vocabulary_id = id(vocabulary)
        cached_vocabulary = self._cached_vocabularies.get(vocabulary_id)

        if cached_vocabulary is not vocabulary:
            self._cached_vocabularies[vocabulary_id] = vocabulary
            stale_keys = [
                key for key in self._valid_token_cache if key[0] == vocabulary_id
            ]
            for key in stale_keys:
                del self._valid_token_cache[key]

        cache_key = (vocabulary_id, self._state)
        cached = self._valid_token_cache.get(cache_key)
        if cached is not None:
            return cached

        valid = {
            token_id
            for token_id, token_text in vocabulary.items()
            if self._is_valid_transition(token_text)
        }
        self._valid_token_cache[cache_key] = valid

        return valid

    def consume(
        self,
        token_id: int,
        token_text: str,
    ) -> None:
        """Consume one token accepted by the string state machine."""
        del token_id
        if not self._is_valid_transition(token_text):
            raise ValueError("Invalid string token.")

        for char in token_text:
            next_state = self._transition(self._state, char)
            if next_state is None:
                raise ValueError("Invalid transition")
            self._state = next_state

        self._buffer += token_text

    def can_finalize(self) -> bool:
        """Return whether the string can be closed and finalized."""
        return self._state in {StringState.INSIDE, StringState.END}

    def finalize(self) -> None:
        """Close the string when needed and mark it as finished."""
        if not self.can_finalize():
            raise ValueError("String is not complete.")

        if self._state == StringState.INSIDE:
            self._buffer += '"'
            self._state = StringState.END

        self._finished = True

    def finished(self) -> bool:
        """Return whether the decoder has been finalized."""
        return self._finished

    def value(self) -> str:
        """Return the finalized unquoted string value."""
        if not self._finished:
            raise ValueError("String not complete.")

        return self._buffer[1:-1]

    def current_text(self) -> str:
        """Return the generated quoted string text."""
        return self._buffer
