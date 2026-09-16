"""Select a value from finite semantic candidates."""

from src.decoder.candidate_builder import (
    Candidate,
    regex_candidates,
    replacement_candidates,
)
from src.llm import LLM
from src.models import FunctionDefinition


class SemanticCandidateSelector:
    """Use the LLM to choose among finite prompt-derived candidates."""

    def __init__(self, llm: LLM) -> None:
        """Store the language-model wrapper used for candidate selection."""
        self._llm = llm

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
        return self._select_labeled_candidate(selection_prompt, candidates)

    def _select_labeled_candidate(
        self,
        selection_prompt: str,
        candidates: list[Candidate],
    ) -> str:
        """Use greedy token masking to choose one labeled candidate value."""
        if len(candidates) == 1:
            return candidates[0][1]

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

    def _best_token(self, input_ids: list[int], valid_tokens: set[int]) -> int:
        """Return the only token or the valid token with the highest logit."""
        if len(valid_tokens) == 1:
            return next(iter(valid_tokens))
        logits = self._llm.get_logits(input_ids)
        return max(valid_tokens, key=lambda token_id: logits[token_id])
