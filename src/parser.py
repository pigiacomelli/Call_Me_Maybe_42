"""
Functions responsible for reading the project's JSON input files.
"""

import json
from pathlib import Path

from pydantic import ValidationError

from src.errors import (
    FileReadError,
    InvalidJsonError,
    InvalidSchemaError,
)
from src.models import FunctionDefinition, PromptInput


class Parser:
    """
    Utility class responsible for loading and validating the project's
    input JSON files.
    """

    @staticmethod
    def _load_json(path: str) -> list[dict]:
        """
        Read a JSON file and return its contents.
        """

        try:
            with open(Path(path), "r", encoding="utf-8") as file:
                data: list[dict] = json.load(file)
                return data

        except FileNotFoundError as exc:
            raise FileReadError(
                f"File '{path}' was not found."
            ) from exc

        except PermissionError as exc:
            raise FileReadError(
                f"Permission denied while reading '{path}'."
            ) from exc

        except json.JSONDecodeError as exc:
            raise InvalidJsonError(
                f"Invalid JSON inside '{path}'."
            ) from exc

    @staticmethod
    def load_functions(
        path: str,
    ) -> list[FunctionDefinition]:
        """
        Load every function definition from a JSON file.
        """

        data = Parser._load_json(path)

        try:
            return [
                FunctionDefinition(**item)
                for item in data
            ]

        except ValidationError as exc:
            raise InvalidSchemaError(
                "Invalid function definition schema."
            ) from exc

    @staticmethod
    def load_prompts(
        path: str,
    ) -> list[PromptInput]:
        """
        Load every prompt from a JSON file.
        """

        data = Parser._load_json(path)

        try:
            return [
                PromptInput(**item)
                for item in data
            ]

        except ValidationError as exc:
            raise InvalidSchemaError(
                "Invalid prompt schema."
            ) from exc
