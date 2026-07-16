import json
import numpy as np

from src.llm import LLM
from src.models import FunctionDefinition, ParameterDefinition
from src.value_decoders.factory import ValueDecoderFactory


class Decoder:

    def __init__(self, llm: LLM):
        self._llm = llm
        self._vocabulary = self._llm.id_to_token
    def decode(
        self,
        prompt: str,
        selected_function: FunctionDefinition,
    ) -> dict:
        """
        Generate a function call from a natural language prompt.
        """

        result = {
            "prompt": prompt,
            "name": selected_function.name,
            "parameters": {},
        }

        for parameter_name, parameter in selected_function.parameters.items():

            value = self._generate_parameter(
                prompt,
                selected_function,
                parameter_name,
                parameter,
                result["parameters"],
            )

            result["parameters"][parameter_name] = value

        return result
    def _generate_parameter(
        self,
        prompt: str,
        selected_function: FunctionDefinition,
        parameter_name: str,
        parameter: ParameterDefinition,
        previous_parameters: dict,
    ):
        """
        Generate a single parameter using constrained decoding.
        """

        decoder = ValueDecoderFactory.create(parameter.type)

        separator_tokens = set()
        for tid, text in self._vocabulary.items():
            if not text:
                continue
            s = text.lstrip(" \t\r\n")
            if not s:
                # purely whitespace/newlines
                separator_tokens.add(tid)
            elif s.startswith(",") or s.startswith("}"):
                separator_tokens.add(tid)

        while not decoder.finished():

            # Build the prompt for the current generation step
            llm_prompt = self._build_prompt(
                prompt,
                selected_function,
                parameter_name,
                decoder.current_text(),
                previous_parameters,
            )

            # Encode prompt
            input_ids = list(self._llm.encode(llm_prompt))

            # Query the model
            logits = self._llm.get_logits(input_ids)

            # Ask the decoder which tokens are valid
            decoder_valid_tokens = decoder.valid_tokens(
                self._vocabulary
            )

            valid_tokens = set(decoder_valid_tokens)
            if decoder.can_finalize():
                valid_tokens.update(separator_tokens)

            # Mask invalid tokens
            masked_logits = self._mask_logits(
                logits,
                valid_tokens,
            )

            # Select next token
            token_id = self._select_token(
                masked_logits
            )
            
            token_text = self._vocabulary[token_id]

            if token_id in separator_tokens and token_id not in decoder_valid_tokens:
                decoder.finalize()
                break

            # Consume generated token
            decoder.consume(
                token_id,
                token_text,
            )

        return decoder.value()
    
    def _build_prompt(
        self,
        prompt: str,
        selected_function: FunctionDefinition,
        parameter_name: str,
        generated_value: str,
        previous_parameters: dict,
    ) -> str:
        """
        Build the prompt used for constrained decoding.
        """
        
        # Adding previously generated parameters gives the LLM context 
        # so it doesn't repeat the same extraction (e.g. grabbing 265 for both a and b).
        prev_context = ""
        if previous_parameters:
            prev_context = "Previously generated parameters:\n" + "\n".join(
                [f"{k}: {v}" for k, v in previous_parameters.items()]
            ) + "\n\n"

        return (
            f"User request:\n{prompt}\n\n"
            f"Selected function:\n{selected_function.name}\n\n"
            f"{prev_context}"
            f"Current parameter:\n{parameter_name}\n\n"
            f"Current value:\n{generated_value}"
        )


    def _mask_logits(
        self,
        logits: list[float],
        valid_tokens: set[int],
    ) -> np.ndarray:
        """
        Mask every invalid token by assigning it -infinity.

        Only tokens contained in valid_tokens can be selected.
        """

        masked = np.full(len(logits), -np.inf)

        for token in valid_tokens:
            masked[token] = logits[token]

        return masked
    def _select_token(
    self,
    masked_logits: np.ndarray,
    ) -> int:
        """
        Select the most probable valid token.
        """

        return int(np.argmax(masked_logits))