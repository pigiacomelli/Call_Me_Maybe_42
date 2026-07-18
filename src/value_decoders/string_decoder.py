from enum import Enum
from src.value_decoders.base import ValueDecoder


class StringState(Enum):
    START = 1
    INSIDE = 2
    ESCAPE = 3
    END = 4


class StringDecoder(ValueDecoder):

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._buffer: str = ""
        self._finished: bool = False
        self._state = StringState.START

    def _transition(self, state: StringState, char: str) -> StringState | None:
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
        valid: set[int] = set()

        for token_id, token_text in vocabulary.items():
            if self._is_valid_transition(token_text):
                valid.add(token_id)

        return valid

    def consume(
        self,
        token_id: int,
        token_text: str,
    ) -> None:
        if not self._is_valid_transition(token_text):
            raise ValueError("Invalid string token.")

        for char in token_text:
            next_state = self._transition(self._state, char)
            if next_state is None:
                raise ValueError("Invalid transition")
            self._state = next_state

        self._buffer += token_text

    def can_finalize(self) -> bool:
        return self._state == StringState.END

    def finalize(self) -> None:
        if self._state != StringState.END:
            raise ValueError("String is not complete.")
        self._finished = True

    def finished(self) -> bool:
        return self._finished

    def value(self) -> str:
        if not self._finished:
            raise ValueError("String not complete.")

        return self._buffer[1:-1]

    def current_text(self) -> str:
        return self._buffer
