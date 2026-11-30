"""Tests for generated function-call validation."""

import pytest

from src.errors import ValidationError
from src.models import (
    FunctionCall,
    FunctionDefinition,
    ParameterDefinition,
    ReturnDefinition,
)
from src.validator import Validator


@pytest.fixture
def sample_function() -> FunctionDefinition:
    """Return a function schema containing every supported parameter type."""

    return FunctionDefinition(
        name="get_weather",
        description="Get weather info",
        parameters={
            "location": ParameterDefinition(type="string"),
            "days": ParameterDefinition(type="number"),
            "include_alerts": ParameterDefinition(type="boolean"),
        },
        returns=ReturnDefinition(type="string"),
    )


def test_validator_valid_json(sample_function: FunctionDefinition) -> None:
    call = FunctionCall(
        prompt="weather",
        name="get_weather",
        parameters={"location": "Tokyo", "days": 3.0, "include_alerts": True},
    )

    Validator.validate([call], [sample_function])


def test_validator_accepts_integer_schema_value() -> None:
    function = FunctionDefinition(
        name="is_even",
        description="Check whether a number is even",
        parameters={"n": ParameterDefinition(type="integer")},
        returns=ReturnDefinition(type="boolean"),
    )
    call = FunctionCall(
        prompt="Is 4 even?",
        name="is_even",
        parameters={"n": 4},
    )

    Validator.validate([call], [function])


def test_validator_missing_parameter(sample_function: FunctionDefinition) -> None:
    call = FunctionCall(
        prompt="weather",
        name="get_weather",
        parameters={"location": "Tokyo", "days": 3},
    )

    with pytest.raises(ValidationError, match="Missing parameter 'include_alerts'"):
        Validator.validate([call], [sample_function])


def test_validator_extra_parameter(sample_function: FunctionDefinition) -> None:
    call = FunctionCall(
        prompt="weather",
        name="get_weather",
        parameters={
            "location": "Tokyo",
            "days": 3.0,
            "include_alerts": True,
            "extra": "bad",
        },
    )

    with pytest.raises(ValidationError, match="Unexpected parameter 'extra'"):
        Validator.validate([call], [sample_function])


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        (
            {"location": 123, "days": 3.0, "include_alerts": True},
            "must be a string",
        ),
        (
            {"location": "Tokyo", "days": "3", "include_alerts": True},
            "must be a number",
        ),
        (
            {"location": "Tokyo", "days": 3.0, "include_alerts": "yes"},
            "must be a boolean",
        ),
    ],
)
def test_validator_rejects_incorrect_types(
    sample_function: FunctionDefinition,
    parameters: dict[str, object],
    message: str,
) -> None:
    call = FunctionCall(
        prompt="weather",
        name="get_weather",
        parameters=parameters,
    )

    with pytest.raises(ValidationError, match=message):
        Validator.validate([call], [sample_function])
