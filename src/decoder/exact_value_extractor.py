"""Extract unambiguous parameter values directly from user prompts."""

from decimal import Decimal, InvalidOperation
import re

from src.models import FunctionDefinition, ParameterDefinition


class ExactValueExtractor:
    """Extract values only when the prompt-to-schema mapping is unambiguous."""

    @classmethod
    def extract(
        cls,
        prompt: str,
        selected_function: FunctionDefinition,
        parameter_name: str,
        parameter: ParameterDefinition,
    ) -> tuple[bool, object]:
        """Return an exact prompt value or signal that generation is required."""
        if parameter.type in {"number", "integer"}:
            return cls._extract_number(
                prompt,
                selected_function,
                parameter_name,
                parameter,
            )

        if parameter.type == "string":
            return cls._extract_string(
                prompt,
                selected_function,
                parameter_name,
            )

        return False, ""

    @staticmethod
    def quoted_values(prompt: str) -> list[str]:
        """Extract non-empty single- and double-quoted values from a prompt."""
        pattern = re.compile(r"([\"'])(.*?)(?<!\\)\1")
        return [
            match.group(2)
            for match in pattern.finditer(prompt)
            if match.group(2)
        ]

    @staticmethod
    def _extract_number(
        prompt: str,
        selected_function: FunctionDefinition,
        parameter_name: str,
        parameter: ParameterDefinition,
    ) -> tuple[bool, object]:
        """Map numeric prompt values to numeric parameters in schema order."""
        number_texts = re.findall(
            r"(?<![\w.])-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?",
            prompt,
        )
        number_parameters = [
            name
            for name, definition in selected_function.parameters.items()
            if definition.type in {"number", "integer"}
        ]
        if len(number_texts) != len(number_parameters):
            return False, ""

        index = number_parameters.index(parameter_name)
        text = number_texts[index]
        if parameter.type == "number":
            return True, float(text)

        try:
            integer_value = Decimal(text)
        except InvalidOperation:
            return False, ""
        if integer_value != integer_value.to_integral_value():
            return False, ""
        return True, int(integer_value)

    @classmethod
    def _extract_string(
        cls,
        prompt: str,
        selected_function: FunctionDefinition,
        parameter_name: str,
    ) -> tuple[bool, object]:
        """Extract strings with explicit, schema-specific prompt boundaries."""
        normalized_name = parameter_name.casefold()
        if normalized_name in {"regex", "pattern", "replacement"}:
            return False, ""

        if normalized_name == "database":
            explicit_database = re.search(
                r"\b(?:on|from)\s+(?:the\s+)?([\w-]+)\s+database\b",
                prompt,
                flags=re.IGNORECASE,
            )
            if explicit_database:
                return True, explicit_database.group(1)

        if normalized_name == "template":
            explicit_template = re.fullmatch(
                r"\s*format\s+template\s*:\s*(.+?)\s*",
                prompt,
                flags=re.IGNORECASE | re.DOTALL,
            )
            if explicit_template:
                return True, explicit_template.group(1)

        quoted_values = cls.quoted_values(prompt)
        if normalized_name in {"source", "source_string", "text"}:
            explicit_source = re.search(
                r"\b(?:in|from|source(?:\s+string)?|text)\s+([\"'])(.*?)\1",
                prompt,
                flags=re.IGNORECASE,
            )
            if explicit_source and explicit_source.group(2):
                return True, explicit_source.group(2)
            if quoted_values:
                return True, max(quoted_values, key=len)

        if normalized_name == "name" and not quoted_values:
            explicit_name = re.fullmatch(
                r"\s*(?:greet|welcome)\s+(.+?)\s*[.!?]?\s*",
                prompt,
                flags=re.IGNORECASE,
            )
            if explicit_name and explicit_name.group(1):
                return True, explicit_name.group(1).strip()

        string_parameters = [
            name
            for name, definition in selected_function.parameters.items()
            if definition.type == "string"
        ]
        if len(quoted_values) == 1 and len(string_parameters) == 1:
            return True, quoted_values[0]

        return False, ""
