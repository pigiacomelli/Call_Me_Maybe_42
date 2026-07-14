"""
Orchestration pipeline to decode, validate, and save function calls.
"""

import json
from src.decoder import ConstrainedDecoder
from src.llm import LLM
from src.models import FunctionDefinition, FunctionCall
from src.validator import validate_function_call


class GeneratorPipeline:
    """Orchestrator pipeline for translating prompts to function calls."""

    def __init__(self, llm: LLM, functions: list[FunctionDefinition]) -> None:
        """
        Initialize the generator pipeline.

        Parameters
        ----------
        llm : LLM
            The initialized LLM wrapper.
        functions : list[FunctionDefinition]
            The list of available functions.
        """
        self.decoder = ConstrainedDecoder(llm, functions)
        self.functions = functions

    def process_prompt(self, prompt_text: str) -> FunctionCall:
        """
        Translate a prompt to a validated function call.

        Parameters
        ----------
        prompt_text : str
            The prompt string.

        Returns
        -------
        FunctionCall
            The validated FunctionCall.
        """
        # Run constrained decoding
        generated_json_str = self.decoder.generate(prompt_text)

        # Parse generated JSON
        try:
            call_dict = json.loads(generated_json_str)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Generated JSON is malformed: '{generated_json_str}'. "
                f"Error: {e}"
            ) from e

        # Validate against schemas
        func_call = validate_function_call(call_dict, self.functions)
        func_call.prompt = prompt_text
        return func_call
