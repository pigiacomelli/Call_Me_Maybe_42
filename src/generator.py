"""Coordinate function selection and constrained parameter decoding."""

from src.decoder import Decoder
from src.models import FunctionDefinition, PromptInput
from src.selector import Selector


class Generator:
    """Coordinate the function-calling pipeline."""

    def __init__(
        self,
        selector: Selector,
        decoder: Decoder,
    ) -> None:
        """Initialize the generator.

        Args:
            selector: Function selector.
            decoder: Parameter decoder.

        """
        self._selector = selector
        self._decoder = decoder

    def generate(
        self,
        prompts: list[PromptInput],
        functions: list[FunctionDefinition],
    ) -> list[dict]:
        """Generate one function call for each prompt.

        Args:
            prompts: Input prompts.
            functions: Available functions.

        Returns:
            A list containing the generated function calls.

        """
        results: list[dict] = []

        for prompt in prompts:
            selected_function = self._selector.select(
                prompt.prompt,
                functions,
            )

            result = self._decoder.decode(
                prompt=prompt.prompt,
                selected_function=selected_function,
            )

            results.append(result)

        return results
