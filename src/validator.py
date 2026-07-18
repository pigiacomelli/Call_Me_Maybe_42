"""
Validate generated function calls.
"""

from src.errors import ValidationError
from src.models import FunctionCall, FunctionDefinition


class Validator:
    """
    Validate generated function calls.
    """

    @staticmethod
    def validate(
        results: list[FunctionCall],
        functions: list[FunctionDefinition],
    ) -> None:
        """
        Validate every generated function call.
        """

        functions_by_name = {
            function.name: function
            for function in functions
        }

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
        """
        Return the corresponding function definition.
        """

        if function_name not in functions:
            raise ValidationError(
                f"Unknown function '{function_name}'."
            )

        return functions[function_name]

    @staticmethod
    def _validate_required_parameters(
        parameters: dict,
        function: FunctionDefinition,
    ) -> None:
        """
        Validate required parameters.
        """

        for parameter in function.parameters:

            if parameter not in parameters:

                raise ValidationError(
                    f"Missing parameter '{parameter}' "
                    f"for function '{function.name}'."
                )

    @staticmethod
    def _validate_extra_parameters(
        parameters: dict,
        function: FunctionDefinition,
    ) -> None:
        """
        Validate unexpected parameters.
        """

        for parameter in parameters:

            if parameter not in function.parameters:

                raise ValidationError(
                    f"Unexpected parameter '{parameter}' "
                    f"for function '{function.name}'."
                )

    @staticmethod
    def _validate_parameter_types(
        parameters: dict,
        function: FunctionDefinition,
    ) -> None:
        """
        Validate parameter types.
        """

        for parameter, value in parameters.items():

            expected_type = (
                function.parameters[parameter].type
            )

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
        """
        Validate a single parameter type.
        """

        if expected_type == "string":

            if not isinstance(value, str):

                raise ValidationError(
                    f"Parameter '{parameter}' "
                    "must be a string."
                )

        elif expected_type == "number":

            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
            ):

                raise ValidationError(
                    f"Parameter '{parameter}' "
                    "must be a number."
                )

        elif expected_type == "boolean":

            if not isinstance(value, bool):

                raise ValidationError(
                    f"Parameter '{parameter}' "
                    "must be a boolean."
                )
