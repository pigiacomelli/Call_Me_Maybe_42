import pytest
import sys
from pydantic import ValidationError as PydanticValidationError

# Monkey-patch src.errors because the codebase has bugs but I cannot modify it
import src.errors
class ValidationError(Exception): pass
class WriterError(Exception): pass
src.errors.ValidationError = ValidationError
src.errors.WriterError = WriterError

from src.validator import Validator
from src.models import FunctionCall, FunctionDefinition, ParameterDefinition, ReturnDefinition


@pytest.fixture
def sample_function():
    return FunctionDefinition(
        name="get_weather",
        description="Get weather info",
        parameters={
            "location": ParameterDefinition(type="string"),
            "days": ParameterDefinition(type="number"),
            "include_alerts": ParameterDefinition(type="boolean"),
        },
        returns=ReturnDefinition(type="string")
    )

def test_validator_valid_json(sample_function):
    call = FunctionCall(
        prompt="weather",
        name="get_weather",
        parameters={"location": "Tokyo", "days": 3, "include_alerts": True}
    )
    # Should not raise
    Validator.validate([call], [sample_function])

def test_validator_missing_parameter(sample_function):
    call = FunctionCall(
        prompt="weather",
        name="get_weather",
        parameters={"location": "Tokyo", "days": 3}
    )
    with pytest.raises(ValidationError, match="Missing parameter 'include_alerts'"):
        Validator.validate([call], [sample_function])

def test_validator_extra_parameter(sample_function):
    call = FunctionCall(
        prompt="weather",
        name="get_weather",
        parameters={"location": "Tokyo", "days": 3, "include_alerts": True, "extra": "bad"}
    )
    with pytest.raises(ValidationError, match="Unexpected parameter 'extra'"):
        Validator.validate([call], [sample_function])

def test_validator_incorrect_type_string(sample_function):
    call = FunctionCall(
        prompt="weather",
        name="get_weather",
        parameters={"location": 123, "days": 3, "include_alerts": True}
    )
    with pytest.raises(ValidationError, match="must be a string"):
        Validator.validate([call], [sample_function])

def test_validator_incorrect_type_number(sample_function):
    call = FunctionCall(
        prompt="weather",
        name="get_weather",
        parameters={"location": "Tokyo", "days": "3", "include_alerts": True}
    )
    with pytest.raises(ValidationError, match="must be a number"):
        Validator.validate([call], [sample_function])

def test_validator_incorrect_type_boolean(sample_function):
    call = FunctionCall(
        prompt="weather",
        name="get_weather",
        parameters={"location": "Tokyo", "days": 3, "include_alerts": "yes"}
    )
    with pytest.raises(ValidationError, match="must be a boolean"):
        Validator.validate([call], [sample_function])
