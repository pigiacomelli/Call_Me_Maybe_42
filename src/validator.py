"""Validate generated function calls against their definitions."""

import math

from src.errors import ValidationError
from src.models import FunctionCall, FunctionDefinition


class Validator:
    """Validate generated calls against the supplied function schemas."""

    @staticmethod
    def validate(
        results: list[FunctionCall],
        functions: list[FunctionDefinition],
    ) -> None:
        """Validate every generated function call."""
        functions_by_name = {function.name: function for function in functions}

        for result in results:
            function = Validator._find_function(
                result.name,
                functions_by_name,
            )

            Validator._validate_required_parameters(
                result.parameters,
                function,
            )

            Validator._validate_extra_parameters(
                result.parameters,
                function,
            )

            Validator._validate_parameter_types(
                result.parameters,
                function,
            )

    @staticmethod
    def _find_function(
        function_name: str,
        functions: dict[str, FunctionDefinition],
    ) -> FunctionDefinition:
        """Return the corresponding function definition."""
        if function_name not in functions:
            raise ValidationError(f"Unknown function '{function_name}'.")

        return functions[function_name]

    @staticmethod
    def _validate_required_parameters(
        parameters: dict[str, object],
        function: FunctionDefinition,
    ) -> None:
        """Ensure that every required parameter is present."""
        for parameter in function.parameters:
            if parameter not in parameters:
                raise ValidationError(
                    f"Missing parameter '{parameter}' for function '{function.name}'."
                )

    @staticmethod
    def _validate_extra_parameters(
        parameters: dict[str, object],
        function: FunctionDefinition,
    ) -> None:
        """Ensure that no unexpected parameter is present."""
        for parameter in parameters:
            if parameter not in function.parameters:
                raise ValidationError(
                    f"Unexpected parameter '{parameter}' "
                    f"for function '{function.name}'."
                )

    @staticmethod
    def _validate_parameter_types(
        parameters: dict[str, object],
        function: FunctionDefinition,
    ) -> None:
        """Validate every generated parameter type."""
        for parameter, value in parameters.items():
            expected_type = function.parameters[parameter].type

            Validator._validate_type(
                parameter,
                value,
                expected_type,
            )

    @staticmethod
    def _validate_type(
        parameter: str,
        value: object,
        expected_type: str,
    ) -> None:
        """Validate one value against its declared schema type."""
        if expected_type == "string":
            if not isinstance(value, str):
                raise ValidationError(f"Parameter '{parameter}' must be a string.")

        elif expected_type == "number":
            if not isinstance(value, float) or not math.isfinite(value):
                raise ValidationError(f"Parameter '{parameter}' must be a number.")

        elif expected_type == "integer":
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValidationError(f"Parameter '{parameter}' must be an integer.")

        elif expected_type == "boolean":
            if not isinstance(value, bool):
                raise ValidationError(f"Parameter '{parameter}' must be a boolean.")
