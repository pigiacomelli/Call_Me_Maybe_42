"""
Pydantic data models for function calling schema representation.
"""

from pydantic import BaseModel


class ParameterDefinition(BaseModel):
    """Definition of a single parameter."""

    type: str


class ReturnDefinition(BaseModel):
    """Definition of the return type."""

    type: str


class FunctionDefinition(BaseModel):
    """Definition of a function, containing its parameters and return type."""

    name: str
    description: str
    parameters: dict[str, ParameterDefinition]
    returns: ReturnDefinition


class PromptInput(BaseModel):
    """Data model representing a prompt input query."""

    prompt: str


class FunctionCall(BaseModel):
    """Data model representing a validated generated function call."""

    prompt: str
    name: str
    parameters: dict[str, object]
