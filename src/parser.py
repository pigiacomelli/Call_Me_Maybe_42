"""
Functions responsible for reading the project's JSON input files.
"""

import json
from pathlib import Path

from pydantic import ValidationError

from .errors import (
    FileReadError,
    InvalidJsonError,
    InvalidSchemaError,
)
from .models import FunctionDefinition, PromptInput


def _load_json(path: str) -> list[dict]:
    """
    Reads a JSON file and returns its contents.

    Args:
        path: Path to the JSON file.

    Returns:
        A list of dictionaries loaded from the JSON file.

    Raises:
        FileReadError:
            If the file cannot be opened.

        InvalidJsonError:
            If the file is not valid JSON.
    """

    try:
        with open(Path(path), "r", encoding="utf-8") as file:
            return json.load(file)

    except FileNotFoundError as e:
        raise FileReadError(
            f"File '{path}' was not found."
        ) from e

    except PermissionError as e:
        raise FileReadError(
            f"Permission denied while reading '{path}'."
        ) from e

    except json.JSONDecodeError as e:
        raise InvalidJsonError(
            f"Invalid JSON inside '{path}'."
        ) from e


def load_functions(path: str) -> list[FunctionDefinition]:
    """
    Loads every function definition from a JSON file.

    Args:
        path: Path to functions_definition.json

    Returns:
        A list of FunctionDefinition objects.
    """

    data = _load_json(path)

    try:
        return [
            FunctionDefinition(**item)
            for item in data
        ]

    except ValidationError as e:
        raise InvalidSchemaError(
            "Invalid function definition schema."
        ) from e


def load_prompts(path: str) -> list[PromptInput]:
    """
    Loads every prompt from a JSON file.

    Args:
        path: Path to function_calling_tests.json

    Returns:
        A list of PromptInput objects.
    """

    data = _load_json(path)

    try:
        return [
            PromptInput(**item)
            for item in data
        ]

    except ValidationError as e:
        raise InvalidSchemaError(
            "Invalid prompt schema."
        ) from e