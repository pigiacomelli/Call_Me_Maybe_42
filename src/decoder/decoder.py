"""Coordinate parameter extraction and constrained value generation."""

from src.decoder.candidate_selector import SemanticCandidateSelector
from src.decoder.constrained_generator import ConstrainedValueGenerator
from src.decoder.exact_value_extractor import ExactValueExtractor
from src.decoder.generation_trace import GenerationObserver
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
        """Initialize extraction, candidate selection, and token generation."""
        self._extractor = ExactValueExtractor()
        self._candidate_selector = SemanticCandidateSelector(llm)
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
        """Route one parameter to its smallest suitable decoding component."""
        exact_value_found, exact_value = self._extractor.extract(
            prompt,
            selected_function,
            parameter_name,
            parameter,
        )
        if exact_value_found:
            return exact_value

        normalized_name = parameter_name.casefold()
        if parameter.type == "string" and (
            "regex" in normalized_name or "pattern" in normalized_name
        ):
            return self._candidate_selector.select_regex(
                prompt,
                selected_function,
                parameter_name,
            )

        if parameter.type == "string" and normalized_name == "replacement":
            replacement = self._candidate_selector.select_replacement(
                prompt,
                selected_function,
                parameter_name,
            )
            if replacement is not None:
                return replacement

        return self._value_generator.generate(
            prompt,
            selected_function,
            parameter_name,
            parameter,
            previous_parameters,
        )
