from value_decoders.base import ValueDecoder


class NumberDecoder(ValueDecoder):
    """
    Constrained decoder for JSON numbers.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """
        Reset the decoder state.
        """
        self._buffer: str = ""
        self._finished: bool = False

    def valid_tokens(
        self,
        vocabulary: dict[int, str],
    ) -> set[int]:
        """
        Return every token that can legally continue the current number.
        """
        valid: set[int] = set()

        for token_id, token_text in vocabulary.items():
            candidate = self._buffer + token_text

            if self._is_valid_number_prefix(candidate):
                valid.add(token_id)

        return valid

    def consume(
    self,
    token_text: str,
) -> None:
        self._buffer += token_text
        self._finished = self._is_complete_number(self._buffer)
        def finished(self) -> bool:
            """
            Return True if the number is complete.
            """
            return self._finished

    def value(self) -> int | float:
        """
        Return the decoded number.
        """
        if not self._finished:
            raise ValueError("Number is not complete.")

        if "." in self._buffer:
            return float(self._buffer)

        return int(self._buffer)

    def _is_valid_number_prefix(self, text: str) -> bool:
        """
        Return True if `text` can still become a valid JSON number.
        """

        # Empty buffer (start of generation)
        if text == "":
            return True

        # Only a minus sign
        if text == "-":
            return True

        # Negative numbers
        if text.startswith("-"):
            body = text[1:]
        else:
            body = text

        # "-" alone was already handled
        if body == "":
            return False

        # Integer
        if body.isdigit():
            # Prevent leading zeros like 01
            if len(body) > 1 and body.startswith("0"):
                return False
            return True

        # Decimal point at the end (still incomplete but valid)
        if body.endswith("."):
            integer = body[:-1]

            if integer.isdigit():
                if len(integer) > 1 and integer.startswith("0"):
                    return False
                return True

            return False

        # Complete decimal
        if "." in body:
            parts = body.split(".")

            if len(parts) != 2:
                return False

            integer, fraction = parts

            if integer == "" or fraction == "":
                return False

            if not integer.isdigit():
                return False

            if not fraction.isdigit():
                return False

            if len(integer) > 1 and integer.startswith("0"):
                return False

            return True

        return False

    def _is_complete_number(self, text: str) -> bool:
        """
        Return True if `text` is already a complete JSON number.
        """

        if not self._is_valid_number_prefix(text):
            return False

        # Prefixes that are still incomplete
        if text in ("", "-"):
            return False

        if text.endswith("."):
            return False

        return True