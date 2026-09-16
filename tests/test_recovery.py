"""Tests for replaceable constrained-generation recovery policies."""

import pytest

from src.decoder.recovery import DefaultRecoveryStrategy


@pytest.mark.parametrize(
    ("parameter_type", "generated_text", "expected"),
    [
        ("string", '"partial', "partial... [MAX_TOKENS]"),
        ("number", "", 0.0),
        ("integer", "", 0),
        ("boolean", "", False),
    ],
)
def test_default_recovery_preserves_schema_type(
    parameter_type: str,
    generated_text: str,
    expected: object,
) -> None:
    strategy = DefaultRecoveryStrategy()

    result = strategy.recover(parameter_type, generated_text)

    assert result == expected
    assert type(result) is type(expected)


def test_default_recovery_rejects_unknown_type() -> None:
    strategy = DefaultRecoveryStrategy()

    with pytest.raises(ValueError, match="Unsupported parameter type"):
        strategy.recover("object", "")
