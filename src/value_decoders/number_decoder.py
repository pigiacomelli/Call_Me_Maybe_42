from enum import Enum
from src.value_decoders.base import ValueDecoder


class NumberState(Enum):
    START = 1
    SIGN = 2
    INTEGER = 3
    DOT = 4
    FRACTION = 5


class NumberDecoder(ValueDecoder):
    """
    Constrained decoder for JSON numbers using an explicit FSM.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """
        Reset the decoder state.
        """
        self._buffer: str = ""
        self._finished: bool = False
        self._state = NumberState.START

    def _transition(self, state: NumberState, char: str) -> NumberState | None:
        if state == NumberState.START:
            if char == "-":
                return NumberState.SIGN
            if char.isdigit():
                return NumberState.INTEGER
            return None
        elif state == NumberState.SIGN:
            if char.isdigit():
                return NumberState.INTEGER
            return None
        elif state == NumberState.INTEGER:
            if char.isdigit():
                if self._buffer == "0" or self._buffer == "-0":
                    return None
                return NumberState.INTEGER
            if char == ".":
                return NumberState.DOT
            return None
        elif state == NumberState.DOT:
            if char.isdigit():
                return NumberState.FRACTION
            return None
        elif state == NumberState.FRACTION:
            if char.isdigit():
                return NumberState.FRACTION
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
        """
        Return every token that can legally continue the current number.
        """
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
            raise ValueError("Invalid number token.")

        for char in token_text:
            next_state = self._transition(self._state, char)
            if next_state is None:
                raise ValueError("Invalid transition")
            self._state = next_state

        self._buffer += token_text

    def can_finalize(self) -> bool:
        """
        Return True if the decoder is in a valid state to be finalized.
        """
        return self._state in (NumberState.INTEGER, NumberState.FRACTION)

    def finalize(self) -> None:
        """
        Mark the generation as finished.
        """
        if self._state not in (NumberState.INTEGER, NumberState.FRACTION):
            raise ValueError(
                f"Number is incomplete at state {self._state.name}.")
        self._finished = True

    def finished(self) -> bool:
        """
        Return True ONLY if finalize() has been called.
        """
        return self._finished

    def current_text(self) -> str:
        return self._buffer

    def value(self) -> int | float:
        """
        Return the decoded number.
        """
        if not self._finished:
            raise ValueError("Number is not complete.")

        if "." in self._buffer:
            return float(self._buffer)

        return int(self._buffer)
