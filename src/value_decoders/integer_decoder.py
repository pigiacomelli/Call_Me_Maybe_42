"""Constrain generated tokens to a valid JSON integer."""

from src.value_decoders.number_decoder import NumberDecoder, NumberState


class IntegerDecoder(NumberDecoder):
    """Decode signed JSON integers while rejecting fractional values."""

    def _transition(self, state: NumberState, char: str) -> NumberState | None:
        """Return the next integer state, rejecting decimal points."""
        next_state = super()._transition(state, char)
        if next_state in (NumberState.DOT, NumberState.FRACTION):
            return None
        return next_state

    def value(self) -> int:
        """Return the finalized JSON integer as an int."""
        if not self.finished():
            raise ValueError("Integer is not complete.")
        return int(self.current_text())
