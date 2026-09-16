"""Generate one schema-constrained parameter value token by token."""

import numpy as np

from src.decoder.generation_trace import GenerationObserver, GenerationStep
from src.llm import LLM
from src.models import FunctionDefinition, ParameterDefinition
from src.decoder.recovery import DefaultRecoveryStrategy, RecoveryStrategy
from src.value_decoders.factory import ValueDecoderFactory


TOKEN_LIMITS: dict[str, int] = {
    "string": 16,
    "number": 6,
    "integer": 6,
    "boolean": 3,
}


class ConstrainedValueGenerator:
    """Run the reusable token-level constrained generation loop."""

    def __init__(
        self,
        llm: LLM,
        observer: GenerationObserver | None = None,
        recovery: RecoveryStrategy | None = None,
    ) -> None:
        """Prepare vocabularies, tracing, and incomplete-value recovery."""
        self._llm = llm
        self._observer = observer
        self._recovery = recovery or DefaultRecoveryStrategy()
        self._vocabulary = self._llm.id_to_token
        number_vocabulary = {
            token_id: self._vocabulary[token_id]
            for token_id in self._llm.number_candidate_ids
        }
        self._candidate_vocabularies = {
            "number": number_vocabulary,
            "integer": number_vocabulary,
            "boolean": {
                token_id: self._vocabulary[token_id]
                for token_id in self._llm.boolean_candidate_ids
            },
        }
        self._separator_tokens = self._find_separator_tokens()

    def generate(
        self,
        prompt: str,
        selected_function: FunctionDefinition,
        parameter_name: str,
        parameter: ParameterDefinition,
        previous_parameters: dict[str, object],
    ) -> object:
        """Generate one value while allowing only schema-compatible tokens."""
        decoder = ValueDecoderFactory.create(parameter.type)
        max_tokens = TOKEN_LIMITS[parameter.type]
        candidate_vocabulary = self._candidate_vocabularies.get(
            parameter.type, self._vocabulary
        )
        llm_prompt = self._build_prompt(
            prompt,
            selected_function,
            parameter_name,
            previous_parameters,
        )
        input_ids = list(self._llm.encode(llm_prompt))
        tokens_generated = 0

        while not decoder.finished() and tokens_generated < max_tokens:
            logits = self._llm.get_logits(input_ids)
            decoder_valid_tokens = decoder.valid_tokens(candidate_vocabulary)
            valid_tokens = set(decoder_valid_tokens)

            if decoder.can_finalize():
                valid_tokens.update(self._separator_tokens)

            if not valid_tokens:
                return self._recovery.recover(
                    parameter.type,
                    decoder.current_text(),
                )

            token_id = self._best_token(logits, valid_tokens)
            token_text = self._vocabulary[token_id]

            if (
                token_id in self._separator_tokens
                and token_id not in decoder_valid_tokens
            ):
                decoder.finalize()
                break

            decoder.consume(token_id, token_text)
            tokens_generated += 1
            input_ids.append(token_id)
            self._notify(
                parameter_name,
                tokens_generated,
                token_id,
                token_text,
                decoder.current_text(),
                len(valid_tokens),
            )

            if tokens_generated >= max_tokens and decoder.can_finalize():
                decoder.finalize()
                break

        if not decoder.finished():
            return self._recovery.recover(
                parameter.type,
                decoder.current_text(),
            )
        return decoder.value()

    def _find_separator_tokens(self) -> set[int]:
        """Return token IDs that can terminate a generated JSON value."""
        return {
            token_id
            for token_id, token_text in self._vocabulary.items()
            if not token_text.lstrip(" \t\r\n")
            or token_text.lstrip(" \t\r\n").startswith((",", "}"))
        }

    @staticmethod
    def _build_prompt(
        prompt: str,
        selected_function: FunctionDefinition,
        parameter_name: str,
        previous_parameters: dict[str, object],
    ) -> str:
        """Build the prompt used for constrained parameter generation."""
        previous_context = ""
        if previous_parameters and parameter_name.casefold() != "replacement":
            previous_context = (
                "Previously generated parameters:\n"
                + "\n".join(
                    f"{name}: {value}" for name, value in previous_parameters.items()
                )
                + "\n\n"
            )

        return (
            "Extract the EXACT parameter value from the user request. "
            "Return only the JSON value without an explanation. "
            "DO NOT fix capitalization, DO NOT evaluate operations, "
            "DO NOT change characters.\n\n"
            f"User request:\n{prompt}\n\n"
            f"Selected function:\n{selected_function.name}\n\n"
            f"{previous_context}"
            f"Current parameter:\n{parameter_name}\n\n"
            "Current value:\n"
        )

    @staticmethod
    def _best_token(
        logits: list[float],
        valid_tokens: set[int],
    ) -> int:
        """Return the highest-scoring valid token."""
        masked = np.full(len(logits), -np.inf)
        for token_id in valid_tokens:
            masked[token_id] = logits[token_id]
        return int(np.argmax(masked))

    def _notify(
        self,
        parameter_name: str,
        step: int,
        token_id: int,
        token_text: str,
        value_text: str,
        valid_token_count: int,
    ) -> None:
        """Emit a generation event when an observer is configured."""
        if self._observer is None:
            return
        self._observer(
            GenerationStep(
                parameter_name=parameter_name,
                step=step,
                token_id=token_id,
                token_text=token_text,
                value_text=value_text,
                valid_token_count=valid_token_count,
            )
        )
