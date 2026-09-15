import pytest

try:
    from src.value_decoders.string_decoder import StringDecoder
except ImportError:
    StringDecoder = None


@pytest.mark.skipif(StringDecoder is None, reason="StringDecoder not implemented")
@pytest.mark.parametrize(
    "value_str, expected",
    [
        ('"hello"', "hello"),
        ('""', ""),
        ('"João"', "João"),
        ('"abc123"', "abc123"),
        ('"hello world"', "hello world"),
        ('"áéíóú"', "áéíóú"),
        ('"caracteres \\"escapados\\""', 'caracteres \\"escapados\\"'),
    ],
)
def test_string_decoder_valid_cases(value_str, expected):
    decoder = StringDecoder()
    for char in value_str:
        decoder.consume(ord(char), char)

    assert decoder.can_finalize() is True
    decoder.finalize()
    assert decoder.finished() is True
    assert decoder.value() == expected


@pytest.mark.skipif(StringDecoder is None, reason="StringDecoder not implemented")
def test_string_decoder_invalid_token():
    decoder = StringDecoder()
    with pytest.raises(ValueError):
        # A string must start with quotes
        decoder.consume(ord("a"), "a")
