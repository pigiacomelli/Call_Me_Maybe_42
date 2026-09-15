import pytest

try:
    from src.value_decoders.boolean_decoder import BooleanDecoder
except ImportError:
    BooleanDecoder = None


@pytest.mark.skipif(BooleanDecoder is None, reason="BooleanDecoder not implemented")
@pytest.mark.parametrize(
    "value_str, expected",
    [
        ("true", True),
        ("false", False),
    ],
)
def test_boolean_decoder_valid_cases(value_str, expected):
    decoder = BooleanDecoder()
    for char in value_str:
        decoder.consume(ord(char), char)

    assert decoder.can_finalize() is True
    decoder.finalize()
    assert decoder.finished() is True
    assert decoder.value() is expected


@pytest.mark.skipif(BooleanDecoder is None, reason="BooleanDecoder not implemented")
def test_boolean_decoder_invalid_token():
    decoder = BooleanDecoder()
    with pytest.raises(ValueError):
        decoder.consume(ord("a"), "a")


@pytest.mark.skipif(BooleanDecoder is None, reason="BooleanDecoder not implemented")
def test_boolean_decoder_premature_finalize():
    decoder = BooleanDecoder()
    decoder.consume(ord("t"), "t")
    with pytest.raises(ValueError):
        decoder.finalize()
