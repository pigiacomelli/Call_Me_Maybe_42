from value_decoders.base import ValueDecoder


class StringDecoder(ValueDecoder):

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

            if self._is_valid_string_prefix(candidate):
                valid.add(token_id)

        return valid

    def consume(
        self,
        token_id: int,
        token_text: str,
    ) -> None:
        candidate = self._buffer + token_text

        if not self._is_valid_string_prefix(candidate):
            raise ValueError("Invalid string token.")

        self._buffer = candidate
        self._finished = self._is_complete_string(self._buffer)

    def finished(self) -> bool:
        return self._finished

    def value(self) -> str:
        if not self._finished:
            raise ValueError("String not complete.")

        return self._buffer[1:-1]

    def _is_valid_string_prefix(self, text: str) -> bool:

        if text == "":
            return True

        if text[0] != '"':
            return False

        escaped = False

        for i in range(1, len(text)):

            c = text[i]

            if escaped:
                escaped = False
                continue

            if c == "\\":
                escaped = True
                continue

            if c == '"':
                # Closing quote must be the last character
                return i == len(text) - 1

        return True

    def _is_complete_string(self, text: str) -> bool:

        if not self._is_valid_string_prefix(text):
            return False

        if len(text) < 2:
            return False

        return text.endswith('"')