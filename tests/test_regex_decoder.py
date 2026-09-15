"""Tests for constrained regular-expression decoding."""

import pytest

from src.value_decoders.regex_decoder import RegexDecoder


@pytest.mark.parametrize(
    "encoded, expected",
    [
        ('"[A-Z]+"', "[A-Z]+"),
        ('"\\w+"', "\\w+"),
        ('"(foo|bar)?"', "(foo|bar)?"),
        ('"^item-[1-9]$"', "^item-[1-9]$"),
    ],
)
def test_regex_decoder_valid_values(
    encoded: str,
    expected: str,
) -> None:
    decoder = RegexDecoder()

    for char in encoded:
        decoder.consume(ord(char), char)

    assert decoder.can_finalize()
    decoder.finalize()
    assert decoder.value() == expected


@pytest.mark.parametrize("invalid", ['"a\nb"', '"a\rb"', '"a@b"'])
def test_regex_decoder_rejects_invalid_characters(invalid: str) -> None:
    decoder = RegexDecoder()

    with pytest.raises(ValueError):
        for char in invalid:
            decoder.consume(ord(char), char)


def test_regex_decoder_can_close_open_value() -> None:
    decoder = RegexDecoder()

    for char in '"[A-Z]+':
        decoder.consume(ord(char), char)

    assert decoder.can_finalize()
    decoder.finalize()
    assert decoder.current_text() == '"[A-Z]+"'
    assert decoder.value() == "[A-Z]+"


def test_regex_decoder_rejects_obvious_repetition() -> None:
    decoder = RegexDecoder()

    for char in '"ab':
        decoder.consume(ord(char), char)

    decoder.consume(0, "ab")

    with pytest.raises(ValueError):
        decoder.consume(0, "ab")
