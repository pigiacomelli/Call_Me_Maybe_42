"""Tests for constrained JSON integer decoding."""

import pytest

from src.value_decoders.integer_decoder import IntegerDecoder


@pytest.mark.parametrize("value_text", ["0", "1", "-1", "23", "1234567"])
def test_integer_decoder_returns_int(value_text: str) -> None:
    decoder = IntegerDecoder()
    for character in value_text:
        decoder.consume(ord(character), character)

    decoder.finalize()

    assert decoder.value() == int(value_text)
    assert isinstance(decoder.value(), int)


def test_integer_decoder_rejects_decimal_point() -> None:
    decoder = IntegerDecoder()
    decoder.consume(ord("2"), "2")

    with pytest.raises(ValueError):
        decoder.consume(ord("."), ".")
