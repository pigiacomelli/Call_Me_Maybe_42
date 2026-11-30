"""Coordinate semantic and schema-constrained parameter generation."""

from decimal import Decimal

from src.decoder.candidate_selector import SemanticCandidateSelector
from src.decoder.constrained_generator import ConstrainedValueGenerator
from src.decoder.generation_trace import GenerationObserver, TraceMessage
from src.decoder.recovery import RecoveryStrategy
from src.llm import LLM
from src.models import FunctionDefinition, ParameterDefinition


class Decoder:
    """Build function parameters through focused decoding components."""

    def __init__(
        self,
        llm: LLM,
        observer: GenerationObserver | None = None,
        recovery: RecoveryStrategy | None = None,
    ) -> None:
        """Initialize semantic selection and token generation."""
        self._observer = observer
        self._candidate_selector = SemanticCandidateSelector(llm, observer=observer)
        self._value_generator = ConstrainedValueGenerator(
            llm,
            observer=observer,
            recovery=recovery,
        )

    def decode(
        self,
        prompt: str,
        selected_function: FunctionDefinition,
    ) -> dict[str, object]:
        """Generate a complete function call for one user prompt."""
        self._trace(f"function={selected_function.name}")
        parameters: dict[str, object] = {}
        for parameter_name, parameter in selected_function.parameters.items():
            parameters[parameter_name] = self._decode_parameter(
                prompt,
                selected_function,
                parameter_name,
                parameter,
                parameters,
            )

        return {
            "prompt": prompt,
            "name": selected_function.name,
            "parameters": parameters,
        }

    def _decode_parameter(
        self,
        prompt: str,
        selected_function: FunctionDefinition,
        parameter_name: str,
        parameter: ParameterDefinition,
        previous_parameters: dict[str, object],
    ) -> object:
        """Route one parameter to a constrained decoding component."""
        normalized_name = parameter_name.casefold()
        if parameter.type == "string" and (
            "regex" in normalized_name or "pattern" in normalized_name
        ):
            value = self._candidate_selector.select_regex(
                prompt,
                selected_function,
                parameter_name,
            )
            self._trace(
                f"parameter={parameter_name} method=semantic value={value!r}"
            )
            return value

        if parameter.type == "string" and normalized_name == "replacement":
            replacement = self._candidate_selector.select_replacement(
                prompt,
                selected_function,
                parameter_name,
            )
            if replacement is not None:
                self._trace(
                    f"parameter={parameter_name} "
                    f"method=semantic value={replacement!r}"
                )
                return replacement

        selected_value = self._candidate_selector.select_parameter(
            prompt,
            selected_function,
            parameter_name,
            parameter.type,
            previous_parameters,
        )
        if selected_value is not None:
            converted_value = self._convert_value(selected_value, parameter.type)
            self._trace(
                f"parameter={parameter_name} "
                f"method=candidate_constrained value={converted_value!r}"
            )
            return converted_value

        generated_value = self._value_generator.generate(
            prompt,
            selected_function,
            parameter_name,
            parameter,
            previous_parameters,
        )
        self._trace(
            f"parameter={parameter_name} "
            f"method=constrained value={generated_value!r}"
        )
        return generated_value

    @staticmethod
    def _convert_value(value: str, parameter_type: str) -> object:
        """Convert a selected text candidate to its schema type."""
        if parameter_type == "number":
            return float(value)
        if parameter_type == "integer":
            return int(Decimal(value))
        if parameter_type == "boolean":
            return value.casefold() == "true"
        return value

    def _trace(self, message: str) -> None:
        """Emit a high-level decision when tracing is enabled."""
        if self._observer is not None:
            self._observer(TraceMessage(message))
