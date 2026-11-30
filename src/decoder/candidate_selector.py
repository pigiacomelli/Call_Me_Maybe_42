"""Select a value from finite semantic candidates."""

from decimal import Decimal

from src.decoder.candidate_builder import (
    Candidate,
    parameter_candidates,
    regex_candidates,
    replacement_candidates,
)
from src.decoder.generation_trace import GenerationObserver, GenerationStep
from src.llm import LLM
from src.models import FunctionDefinition


class SemanticCandidateSelector:
    """Use the LLM to choose among finite prompt-derived candidates."""

    def __init__(
        self,
        llm: LLM,
        observer: GenerationObserver | None = None,
    ) -> None:
        """Store the language-model wrapper used for candidate selection."""
        self._llm = llm
        self._observer = observer

    def select_parameter(
        self,
        prompt: str,
        selected_function: FunctionDefinition,
        parameter_name: str,
        parameter_type: str,
        previous_parameters: dict[str, object],
    ) -> str | None:
        """Select a prompt value through constrained candidate decoding."""
        candidates = parameter_candidates(prompt, parameter_name, parameter_type)
        if parameter_type in {"number", "integer"}:
            remaining = candidates.copy()
            for previous in previous_parameters.values():
                if type(previous) not in (int, float):
                    continue
                for candidate in remaining:
                    if Decimal(candidate[1]) == Decimal(str(previous)):
                        remaining.remove(candidate)
                        break
            candidates = remaining or candidates
        if not candidates:
            return None
        return self._select(
            prompt,
            selected_function,
            parameter_name,
            candidates,
            (
                f"Previously selected arguments: {previous_parameters!r}. "
                "Choose the exact value for this parameter, allowing repeated values. "
                "Return exactly one candidate name."
            ),
            "Selected value:",
        )

    def select_regex(
        self,
        prompt: str,
        selected_function: FunctionDefinition,
        parameter_name: str,
    ) -> str:
        """Select a regular expression through constrained candidate decoding."""
        return self._select(
            prompt,
            selected_function,
            parameter_name,
            regex_candidates(prompt),
            (
                "Choose the category that describes what the user wants to match. "
                "Return exactly one category name from the list."
            ),
            "Selected category:",
        )

    def select_replacement(
        self,
        prompt: str,
        selected_function: FunctionDefinition,
        parameter_name: str,
    ) -> str | None:
        """Select a replacement from prompt-derived constrained choices."""
        candidates = replacement_candidates(prompt)
        if not candidates:
            return None
        return self._select(
            prompt,
            selected_function,
            parameter_name,
            candidates,
            (
                "Choose the replacement value requested by the user. It normally "
                "appears after words such as 'with', 'to', or 'using'. Return exactly "
                "one candidate name."
            ),
            "Selected replacement:",
        )

    def _select(
        self,
        prompt: str,
        selected_function: FunctionDefinition,
        parameter_name: str,
        candidates: list[Candidate],
        instruction: str,
        result_label: str,
    ) -> str:
        """Build one shared selection prompt and decode a candidate label."""
        candidate_lines = "\n".join(
            f"- {label}: {description}" for label, _, description in candidates
        )
        selection_prompt = (
            f"{instruction}\n\n"
            f"Candidates:\n{candidate_lines}\n\n"
            f"User request:\n{prompt}\n\n"
            f"Selected function:\n{selected_function.name}\n\n"
            f"Current parameter:\n{parameter_name}\n\n"
            f"{result_label}\n"
        )
        return self._select_labeled_candidate(
            selection_prompt,
            candidates,
            parameter_name,
        )

    def _select_labeled_candidate(
        self,
        selection_prompt: str,
        candidates: list[Candidate],
        parameter_name: str,
    ) -> str:
        """Use greedy token masking to choose one labeled candidate value."""
        input_ids = list(self._llm.encode(selection_prompt))
        tokenized: dict[tuple[int, ...], str] = {}
        values_by_label = {label: value for label, value, _ in candidates}

        for label in values_by_label:
            full_ids = list(self._llm.encode(selection_prompt + label))
            candidate_ids = tuple(full_ids[len(input_ids) :])
            if full_ids[: len(input_ids)] != input_ids:
                candidate_ids = tuple(self._llm.encode(label))
            if candidate_ids:
                tokenized.setdefault(candidate_ids, label)

        generated_ids: list[int] = []
        while True:
            active = {
                token_ids: label
                for token_ids, label in tokenized.items()
                if token_ids[: len(generated_ids)] == tuple(generated_ids)
            }
            complete = [
                label
                for token_ids, label in active.items()
                if len(token_ids) == len(generated_ids)
            ]
            if complete:
                return values_by_label[complete[0]]

            valid_tokens = {
                token_ids[len(generated_ids)]
                for token_ids in active
                if len(token_ids) > len(generated_ids)
            }
            if not valid_tokens:
                raise RuntimeError("No valid labeled candidate remains.")

            next_token = self._best_token(input_ids, valid_tokens)
            generated_ids.append(next_token)
            input_ids.append(next_token)
            self._notify(
                parameter_name,
                len(generated_ids),
                next_token,
                "".join(self._llm.id_to_token[token] for token in generated_ids),
                len(valid_tokens),
            )

    def _best_token(self, input_ids: list[int], valid_tokens: set[int]) -> int:
        """Return the only token or the valid token with the highest logit."""
        if len(valid_tokens) == 1:
            return next(iter(valid_tokens))
        logits = self._llm.get_logits(input_ids)
        return max(valid_tokens, key=lambda token_id: logits[token_id])

    def _notify(
        self,
        parameter_name: str,
        step: int,
        token_id: int,
        value_text: str,
        valid_token_count: int,
    ) -> None:
        """Emit one constrained candidate-decoding event when tracing is enabled."""
        if self._observer is None:
            return
        self._observer(
            GenerationStep(
                parameter_name=parameter_name,
                step=step,
                token_id=token_id,
                token_text=self._llm.id_to_token[token_id],
                value_text=value_text,
                valid_token_count=valid_token_count,
            )
        )
