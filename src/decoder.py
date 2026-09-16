"""Generate function parameters using constrained decoding."""

import re

import numpy as np

from src.llm import LLM
from src.models import FunctionDefinition, ParameterDefinition
from src.value_decoders.factory import ValueDecoderFactory


class Decoder:
    """Generate function parameters using constrained decoding."""

    def __init__(self, llm: LLM) -> None:
        """Initialize the decoder.

        Args:
            llm: Language model wrapper.

        """
        self._llm = llm
        self._vocabulary = self._llm.id_to_token
        self._number_vocabulary = {
            token_id: self._vocabulary[token_id]
            for token_id in self._llm.number_candidate_ids
        }
        self._boolean_vocabulary = {
            token_id: self._vocabulary[token_id]
            for token_id in self._llm.boolean_candidate_ids
        }
        self._separator_tokens = self._find_separator_tokens()

    def _find_separator_tokens(self) -> set[int]:
        """Return token IDs that can terminate a generated JSON value."""
        separators: set[int] = set()

        for token_id, token_text in self._vocabulary.items():
            normalized = token_text.lstrip(" \t\r\n")
            if not normalized or normalized.startswith((",", "}")):
                separators.add(token_id)

        return separators

    def decode(
        self,
        prompt: str,
        selected_function: FunctionDefinition,
    ) -> dict[str, object]:
        """Generate a function call from a natural-language prompt.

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

        for parameter_name, parameter in selected_function.parameters.items():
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
        """Generate a single parameter using constrained decoding.

        Args:
            prompt: Original user prompt.
            selected_function: Function selected by the LLM.
            parameter_name: Name of the current parameter.
            parameter: Definition of the current parameter.
            previous_parameters: Parameters generated previously.

        Returns:
            Generated parameter value.

        """
        normalized_name = parameter_name.casefold()
        is_regex = parameter.type == "string" and (
            "regex" in normalized_name or "pattern" in normalized_name
        )

        exact_value_found, exact_value = self._exact_value_from_prompt(
            prompt,
            selected_function,
            parameter_name,
            parameter,
        )
        if exact_value_found:
            return exact_value

        if is_regex:
            return self._generate_regex_parameter(
                prompt,
                selected_function,
                parameter_name,
            )

        if parameter.type == "string" and normalized_name == "replacement":
            replacement = self._generate_replacement_parameter(
                prompt,
                selected_function,
                parameter_name,
            )
            if replacement is not None:
                return replacement

        decoder = ValueDecoderFactory.create(
            parameter.type,
            parameter_name,
        )

        if parameter.type == "string":
            max_tokens = 16
        elif parameter.type in {"number", "integer"}:
            max_tokens = 6
        else:
            max_tokens = 3
        tokens_generated = 0

        candidate_vocabulary = self._vocabulary
        if parameter.type in {"number", "integer"}:
            candidate_vocabulary = self._number_vocabulary
        elif parameter.type == "boolean":
            candidate_vocabulary = self._boolean_vocabulary

        llm_prompt = self._build_prompt(
            prompt,
            selected_function,
            parameter_name,
            "",
            previous_parameters,
        )

        input_ids = list(self._llm.encode(llm_prompt))

        while not decoder.finished() and tokens_generated < max_tokens:
            # Obtain logits from the language model.
            logits = self._llm.get_logits(input_ids)

            # Obtain the tokens accepted by the current ValueDecoder.
            decoder_valid_tokens = decoder.valid_tokens(candidate_vocabulary)

            valid_tokens = set(decoder_valid_tokens)

            if decoder.can_finalize():
                valid_tokens.update(self._separator_tokens)

            # Assign negative infinity to all invalid tokens.
            masked_logits = self._mask_logits(
                logits,
                valid_tokens,
            )

            # Select the highest-scoring valid token.
            token_id = self._select_token(masked_logits)
            token_text = self._vocabulary[token_id]

            if (
                token_id in self._separator_tokens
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

            if tokens_generated >= max_tokens and decoder.can_finalize():
                decoder.finalize()
                break

        # Original graceful recovery behavior.
        if not decoder.finished():
            if parameter.type == "string":
                buffer = decoder.current_text()

                if buffer.startswith('"'):
                    buffer = buffer[1:]

                return buffer + "... [MAX_TOKENS]"

            if parameter.type == "number":
                return 0.0

            if parameter.type == "integer":
                return 0

            if parameter.type == "boolean":
                return False

        return decoder.value()

    def _exact_value_from_prompt(
        self,
        prompt: str,
        selected_function: FunctionDefinition,
        parameter_name: str,
        parameter: ParameterDefinition,
    ) -> tuple[bool, object]:
        """Return an unambiguous prompt value or signal that LLM work is needed."""
        if parameter.type in {"number", "integer"}:
            number_texts = re.findall(
                r"(?<![\w.])-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?",
                prompt,
            )
            number_parameters = [
                name
                for name, definition in selected_function.parameters.items()
                if definition.type in {"number", "integer"}
            ]
            if len(number_texts) == len(number_parameters):
                index = number_parameters.index(parameter_name)
                text = number_texts[index]
                if parameter.type == "number":
                    return True, float(text)
                return True, int(text)

        if parameter.type == "string":
            normalized_name = parameter_name.casefold()
            if normalized_name in {"regex", "pattern", "replacement"}:
                return False, ""

            if normalized_name == "database":
                explicit_database = re.search(
                    r"\b(?:on|from)\s+(?:the\s+)?([\w-]+)\s+database\b",
                    prompt,
                    flags=re.IGNORECASE,
                )
                if explicit_database:
                    return True, explicit_database.group(1)

            if normalized_name == "template":
                explicit_template = re.fullmatch(
                    r"\s*format\s+template\s*:\s*(.+?)\s*",
                    prompt,
                    flags=re.IGNORECASE | re.DOTALL,
                )
                if explicit_template:
                    return True, explicit_template.group(1)

            quoted_values = self._quoted_values(prompt)
            if normalized_name in {"source", "source_string", "text"}:
                explicit_source = re.search(
                    r"\b(?:in|from|source(?:\s+string)?|text)\s+([\"'])(.*?)\1",
                    prompt,
                    flags=re.IGNORECASE,
                )
                if explicit_source and explicit_source.group(2):
                    return True, explicit_source.group(2)
                if quoted_values:
                    return True, max(quoted_values, key=len)

            if normalized_name == "name" and not quoted_values:
                explicit_name = re.fullmatch(
                    r"\s*(?:greet|welcome)\s+(.+?)\s*[.!?]?\s*",
                    prompt,
                    flags=re.IGNORECASE,
                )
                if explicit_name and explicit_name.group(1):
                    return True, explicit_name.group(1).strip()

            string_parameters = [
                name
                for name, definition in selected_function.parameters.items()
                if definition.type == "string"
            ]
            if len(quoted_values) == 1 and len(string_parameters) == 1:
                return True, quoted_values[0]

        return False, ""

    @staticmethod
    def _quoted_values(prompt: str) -> list[str]:
        """Extract non-empty single- and double-quoted values from a prompt."""
        pattern = re.compile(r"([\"'])(.*?)(?<!\\)\1")
        return [match.group(2) for match in pattern.finditer(prompt) if match.group(2)]

    def _regex_candidates(
        self,
        prompt: str,
    ) -> list[tuple[str, str, str]]:
        """Build canonical and prompt-derived regex choices."""
        canonical_candidates = [
            ("numbers", "[0-9]+", "numbers or consecutive decimal digits"),
            ("vowels", "[aeiouAEIOU]", "uppercase or lowercase vowels"),
            ("spaces", r"\s+", "spaces or whitespace characters"),
            ("letters", "[A-Za-z]+", "alphabetic letters"),
            ("uppercase", "[A-Z]+", "uppercase letters"),
            ("lowercase", "[a-z]+", "lowercase letters"),
            ("punctuation", "[.,!?]+", "common punctuation marks"),
        ]

        prompt_words = set(re.findall(r"[a-zA-Z]+", prompt.casefold()))
        category_matches = [
            candidate
            for candidate in canonical_candidates
            if candidate[0] in prompt_words
        ]
        if category_matches:
            return category_matches

        explicit_regex = re.search(
            r"\b(?:regex|pattern)\s+([\"'])(.*?)\1",
            prompt,
            flags=re.IGNORECASE,
        )
        if explicit_regex and explicit_regex.group(2):
            value = explicit_regex.group(2)
            return [("explicit_regex", value, f"the regular expression {value!r}")]

        explicit_literal = re.search(
            r"\b(?:word|occurrences?\s+of)\s+([\"'])(.*?)\1",
            prompt,
            flags=re.IGNORECASE,
        )
        if explicit_literal and explicit_literal.group(2):
            value = explicit_literal.group(2)
            return [("literal_match", re.escape(value), f"the literal text {value!r}")]

        literal_candidates: list[tuple[str, str, str]] = []
        known_patterns = {regex for _, regex, _ in canonical_candidates}
        used_labels = {label for label, _, _ in canonical_candidates}
        for index, value in enumerate(self._quoted_values(prompt), start=1):
            if len(value) > 32 or any(character.isspace() for character in value):
                continue

            regex = re.escape(value)
            if regex in known_patterns:
                continue

            normalized = re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_").lower()
            label = normalized if normalized else f"literal_{index}"
            if len(label) > 32 or label in used_labels:
                label = f"literal_{index}"

            literal_candidates.append((label, regex, f"the literal text {value!r}"))
            known_patterns.add(regex)
            used_labels.add(label)

        if literal_candidates:
            return literal_candidates
        return canonical_candidates

    def _generate_regex_parameter(
        self,
        prompt: str,
        selected_function: FunctionDefinition,
        parameter_name: str,
    ) -> str:
        """Select a regex through token-level constrained candidate decoding."""
        candidates = self._regex_candidates(prompt)
        candidate_lines = "\n".join(
            f"- {label}: {description}" for label, _, description in candidates
        )
        selection_prompt = (
            "Choose the category that describes what the user wants to match. "
            "Return exactly one category name from the list.\n\n"
            f"Candidates:\n{candidate_lines}\n\n"
            f"User request:\n{prompt}\n\n"
            f"Selected function:\n{selected_function.name}\n\n"
            f"Current parameter:\n{parameter_name}\n\n"
            "Selected category:\n"
        )
        return self._select_labeled_candidate(selection_prompt, candidates)

    def _replacement_candidates(
        self,
        prompt: str,
    ) -> list[tuple[str, str, str]]:
        """Build prompt-derived and symbolic replacement choices."""
        candidates = [
            ("asterisks", "*", "one asterisk symbol"),
            ("underscores", "_", "one underscore symbol"),
            ("hashes", "#", "one hash symbol"),
            ("dots", ".", "one dot symbol"),
            ("dashes", "-", "one dash symbol"),
            ("slashes", "/", "one slash symbol"),
        ]
        prompt_words = set(re.findall(r"[a-zA-Z]+", prompt.casefold()))
        symbol_matches = [
            candidate
            for candidate in candidates
            if candidate[0] in prompt_words
            or candidate[0].removesuffix("s") in prompt_words
        ]
        if symbol_matches:
            return symbol_matches

        explicit_replacement = re.search(
            r"\b(?:with|to|using|by)\s+([\"'])(.*?)\1",
            prompt,
            flags=re.IGNORECASE,
        )
        if explicit_replacement and explicit_replacement.group(2):
            value = explicit_replacement.group(2)
            return [
                ("literal_replacement", value, f"the literal replacement {value!r}")
            ]

        unquoted_replacement = re.search(
            r"\b(?:with|to|using|by)\s+([^\s,;]+)",
            prompt,
            flags=re.IGNORECASE,
        )
        if unquoted_replacement:
            value = unquoted_replacement.group(1).rstrip(".?!")
            if value:
                return [
                    (
                        "literal_replacement",
                        value,
                        f"the literal replacement {value!r}",
                    )
                ]

        used_labels = {label for label, _, _ in candidates}

        values = [
            value
            for value in self._quoted_values(prompt)
            if len(value) <= 32 and not any(character.isspace() for character in value)
        ]
        values.extend(re.findall(r"\b[A-Z][A-Z0-9_-]*\b", prompt))
        for index, value in enumerate(values, start=1):
            normalized = re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_").lower()
            label = normalized if normalized else f"literal_{index}"
            if len(label) > 32 or label in used_labels:
                label = f"literal_{index}"

            candidates.append((label, value, f"the literal replacement {value!r}"))
            used_labels.add(label)

        return candidates

    def _generate_replacement_parameter(
        self,
        prompt: str,
        selected_function: FunctionDefinition,
        parameter_name: str,
    ) -> str | None:
        """Select a replacement from prompt-derived constrained choices."""
        candidates = self._replacement_candidates(prompt)
        if not candidates:
            return None

        candidate_lines = "\n".join(
            f"- {label}: {description}" for label, _, description in candidates
        )
        selection_prompt = (
            "Choose the replacement value requested by the user. It normally "
            "appears after words such as 'with', 'to', or 'using'. Return exactly "
            "one candidate name.\n\n"
            f"Candidates:\n{candidate_lines}\n\n"
            f"User request:\n{prompt}\n\n"
            f"Selected function:\n{selected_function.name}\n\n"
            f"Current parameter:\n{parameter_name}\n\n"
            "Selected replacement:\n"
        )
        return self._select_labeled_candidate(selection_prompt, candidates)

    def _select_labeled_candidate(
        self,
        selection_prompt: str,
        candidates: list[tuple[str, str, str]],
    ) -> str:
        """Use greedy token masking to choose one labeled candidate value."""
        if len(candidates) == 1:
            return candidates[0][1]

        input_ids = list(self._llm.encode(selection_prompt))
        tokenized: dict[tuple[int, ...], str] = {}

        values_by_label = {label: value for label, value, _ in candidates}
        for label, _, _ in candidates:
            full_ids = list(self._llm.encode(selection_prompt + label))

            if full_ids[: len(input_ids)] == input_ids:
                candidate_ids = tuple(full_ids[len(input_ids) :])
            else:
                candidate_ids = tuple(self._llm.encode(label))

            if candidate_ids:
                tokenized.setdefault(candidate_ids, label)

        generated_ids: list[int] = []

        while True:
            active = {
                token_ids: value
                for token_ids, value in tokenized.items()
                if token_ids[: len(generated_ids)] == tuple(generated_ids)
            }
            complete = [
                value
                for token_ids, value in active.items()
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

            if len(valid_tokens) == 1:
                next_token = next(iter(valid_tokens))
            else:
                logits = self._llm.get_logits(input_ids)
                next_token = max(valid_tokens, key=lambda token_id: logits[token_id])
            generated_ids.append(next_token)
            input_ids.append(next_token)

    def _build_prompt(
        self,
        prompt: str,
        selected_function: FunctionDefinition,
        parameter_name: str,
        generated_value: str,
        previous_parameters: dict[str, object],
    ) -> str:
        """Build the prompt used for constrained decoding.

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
            f"Current value:\n{generated_value}"
        )

    def _mask_logits(
        self,
        logits: list[float],
        valid_tokens: set[int],
    ) -> np.ndarray:
        """Assign negative infinity to every invalid token.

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
        """Select the most probable valid token.

        Args:
            masked_logits: Logits after invalid tokens were masked.

        Returns:
            Selected token ID.

        """
        return int(np.argmax(masked_logits))
