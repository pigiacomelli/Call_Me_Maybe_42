"""
Generate function parameters using constrained decoding.
"""

import numpy as np

from src.llm import LLM
from src.models import FunctionDefinition, ParameterDefinition
from src.value_decoders.factory import ValueDecoderFactory


class Decoder:
    """
    Generate function parameters using constrained decoding.
    """

    def __init__(self, llm: LLM) -> None:
        """
        Initialize the decoder.

        Args:
            llm: Language model wrapper.
        """

        self._llm = llm
        self._vocabulary = self._llm.id_to_token

    def decode(
        self,
        prompt: str,
        selected_function: FunctionDefinition,
    ) -> dict[str, object]:
        """
        Generate a function call from a natural-language prompt.

        Args:
            prompt: Original user prompt.
            selected_function: Function chosen by the selector.

        Returns:
            Generated function call.
        """

        result: dict[str, object] = {
            "prompt": prompt,
            "name": selected_function.name,
            "parameters": {},
        }

        parameters = result["parameters"]

        if not isinstance(parameters, dict):
            raise RuntimeError("Invalid parameters container.")

        for parameter_name, parameter in (
            selected_function.parameters.items()
        ):
            value = self._generate_parameter(
                prompt,
                selected_function,
                parameter_name,
                parameter,
                parameters,
            )

            parameters[parameter_name] = value

        return result

    def _generate_parameter(
        self,
        prompt: str,
        selected_function: FunctionDefinition,
        parameter_name: str,
        parameter: ParameterDefinition,
        previous_parameters: dict[str, object],
    ) -> object:
        """
        Generate a single parameter using constrained decoding.

        Args:
            prompt: Original user prompt.
            selected_function: Function selected by the LLM.
            parameter_name: Name of the current parameter.
            parameter: Definition of the current parameter.
            previous_parameters: Parameters generated previously.

        Returns:
            Generated parameter value.
        """

        decoder = ValueDecoderFactory.create(parameter.type)

        separator_tokens: set[int] = set()

        for token_id, token_text in self._vocabulary.items():
            if not token_text:
                continue

            normalized = token_text.lstrip(" \t\r\n")

            if not normalized:
                separator_tokens.add(token_id)
            elif normalized.startswith(","):
                separator_tokens.add(token_id)
            elif normalized.startswith("}"):
                separator_tokens.add(token_id)

        max_tokens = 50
        tokens_generated = 0

        llm_prompt = self._build_prompt(
            prompt,
            selected_function,
            parameter_name,
            "",
            previous_parameters,
        )

        input_ids = list(self._llm.encode(llm_prompt))

        while (
            not decoder.finished()
            and tokens_generated < max_tokens
        ):
            # Obtain logits from the language model.
            logits = self._llm.get_logits(input_ids)

            # Obtain the tokens accepted by the current ValueDecoder.
            decoder_valid_tokens = decoder.valid_tokens(
                self._vocabulary
            )

            valid_tokens = set(decoder_valid_tokens)

            if decoder.can_finalize():
                valid_tokens.update(separator_tokens)

            # Assign negative infinity to all invalid tokens.
            masked_logits = self._mask_logits(
                logits,
                valid_tokens,
            )

            # Select the highest-scoring valid token.
            token_id = self._select_token(masked_logits)
            token_text = self._vocabulary[token_id]

            if (
                token_id in separator_tokens
                and token_id not in decoder_valid_tokens
            ):
                decoder.finalize()
                break

            decoder.consume(
                token_id,
                token_text,
            )

            tokens_generated += 1

            # Add the generated token to the autoregressive context.
            input_ids.append(token_id)

        # Original graceful recovery behavior.
        if not decoder.finished():
            if parameter.type == "string":
                buffer = decoder.current_text()

                if buffer.startswith('"'):
                    buffer = buffer[1:]

                return buffer + "... [MAX_TOKENS]"

            if parameter.type == "number":
                return 0.0

            if parameter.type == "boolean":
                return False

        return decoder.value()

    def _build_prompt(
        self,
        prompt: str,
        selected_function: FunctionDefinition,
        parameter_name: str,
        generated_value: str,
        previous_parameters: dict[str, object],
    ) -> str:
        """
        Build the prompt used for constrained decoding.

        Args:
            prompt: Original user prompt.
            selected_function: Function selected by the LLM.
            parameter_name: Name of the current parameter.
            generated_value: Text generated so far.
            previous_parameters: Parameters generated previously.

        Returns:
            Prompt provided to the language model.
        """

        previous_context = ""

        if previous_parameters:
            previous_context = (
                "Previously generated parameters:\n"
                + "\n".join(
                    f"{name}: {value}"
                    for name, value in previous_parameters.items()
                )
                + "\n\n"
            )

        return (
            "Extract the EXACT parameter value from the user request. "
            "DO NOT fix capitalization, DO NOT evaluate operations, "
            "DO NOT change characters.\n\n"
            f"User request:\n{prompt}\n\n"
            f"Selected function:\n{selected_function.name}\n\n"
            f"{previous_context}"
            f"Current parameter:\n{parameter_name}\n\n"
            f"Current value:\n{generated_value}"
        )

    def _mask_logits(
        self,
        logits: list[float],
        valid_tokens: set[int],
    ) -> np.ndarray:
        """
        Assign negative infinity to every invalid token.

        Args:
            logits: Scores returned by the language model.
            valid_tokens: Tokens permitted by the current decoder state.

        Returns:
            Masked logits.
        """

        masked = np.full(
            len(logits),
            -np.inf,
        )

        for token_id in valid_tokens:
            masked[token_id] = logits[token_id]

        return masked

    @staticmethod
    def _select_token(
        masked_logits: np.ndarray,
    ) -> int:
        """
        Select the most probable valid token.

        Args:
            masked_logits: Logits after invalid tokens were masked.

        Returns:
            Selected token ID.
        """

        return int(np.argmax(masked_logits))