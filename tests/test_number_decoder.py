import pytest

try:
    from src.value_decoders.number_decoder import NumberDecoder
except ImportError:
    NumberDecoder = None


@pytest.mark.skipif(NumberDecoder is None, reason="NumberDecoder not implemented")
@pytest.mark.parametrize(
    "value_str, expected",
    [
        ("0", 0.0),
        ("1", 1.0),
        ("-1", -1.0),
        ("25", 25.0),
        ("-25", -25.0),
        ("3.14", 3.14),
        ("-2.5", -2.5),
        ("1000000", 1000000.0),
    ],
)
def test_number_decoder_valid_cases(value_str, expected):
    decoder = NumberDecoder()
    for char in value_str:
        decoder.consume(ord(char), char)

    assert decoder.can_finalize() is True
    decoder.finalize()
    assert decoder.finished() is True
    assert decoder.value() == expected
    assert isinstance(decoder.value(), float)


@pytest.mark.skipif(NumberDecoder is None, reason="NumberDecoder not implemented")
def test_number_decoder_invalid_token():
    decoder = NumberDecoder()
    with pytest.raises(ValueError):
        decoder.consume(ord("a"), "a")


@pytest.mark.skipif(NumberDecoder is None, reason="NumberDecoder not implemented")
def test_number_decoder_premature_finalize():
    decoder = NumberDecoder()
    decoder.consume(ord("-"), "-")
    with pytest.raises(ValueError):
        decoder.finalize()
