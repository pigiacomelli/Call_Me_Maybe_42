"""Define strict Pydantic models for function-calling data."""

from typing import Literal

from pydantic import BaseModel, ConfigDict


SupportedType = Literal["string", "number", "integer", "boolean"]


class StrictModel(BaseModel):
    """Base model that rejects unexpected input fields."""

    model_config = ConfigDict(extra="forbid")


class ParameterDefinition(StrictModel):
    """Definition of a single parameter."""

    type: SupportedType


class ReturnDefinition(StrictModel):
    """Definition of the return type."""

    type: SupportedType


class FunctionDefinition(StrictModel):
    """Definition of a function, containing its parameters and return type."""

    name: str
    description: str
    parameters: dict[str, ParameterDefinition]
    returns: ReturnDefinition


class PromptInput(StrictModel):
    """Data model representing a prompt input query."""

    prompt: str


class FunctionCall(StrictModel):
    """Data model representing a validated generated function call."""

    prompt: str
    name: str
    parameters: dict[str, object]
