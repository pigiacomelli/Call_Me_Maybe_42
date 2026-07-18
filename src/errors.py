"""
Custom exception classes for the function calling application.
"""


class ParserError(Exception):
    """Base exception for parser errors."""


class FileReadError(ParserError):
    """Raised when a file cannot be opened."""


class InvalidJsonError(ParserError):
    """Raised when a JSON file is invalid."""


class InvalidSchemaError(ParserError):
    """Raised when the JSON does not match the expected schema."""


class ValidationError(Exception):
    """Raised when validation fails."""


class WriterError(Exception):
    """Raised when writing output fails."""


class LLMError(Exception):
    """Base exception for LLM errors."""


class EmptyPromptError(LLMError):
    """Prompt cannot be empty."""


class VocabularyError(LLMError):
    """Unable to load tokenizer vocabulary."""


class InferenceError(LLMError):
    """Failed to run model inference."""
