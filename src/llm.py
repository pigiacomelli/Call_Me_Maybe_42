"""Wrap the small language model and expose its tokenizer vocabulary."""

import json
from llm_sdk import Small_LLM_Model  # type: ignore[attr-defined]

from src.errors import (
    EmptyPromptError,
    InferenceError,
    VocabularyError,
)


def _bytes_to_unicode() -> dict[int, str]:
    """Build the reversible byte-to-Unicode table used by GPT-style BPE."""
    byte_values = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    unicode_values = list(byte_values)
    extra_index = 0

    for byte_value in range(256):
        if byte_value not in byte_values:
            byte_values.append(byte_value)
            unicode_values.append(256 + extra_index)
            extra_index += 1

    return dict(zip(byte_values, map(chr, unicode_values)))


class LLM:
    """Wrapper around the llm_sdk."""

    def __init__(self) -> None:
        """Load the required Qwen model and prepare token lookup tables."""
        self._model = Small_LLM_Model()

        self.id_to_token: dict[int, str] = {}
        self.token_to_id: dict[str, int] = {}

        # Pre-filtered candidate token lists
        self.number_candidate_ids: list[int] = []
        self.boolean_candidate_ids: list[int] = []
        self.non_quote_token_ids: list[int] = []
        self.quote_token_ids: list[int] = []

        self.load_vocab()

    def load_vocab(self) -> None:
        """Load the tokenizer vocabulary and create lookup tables.

        Creates:
            token_to_id: token -> id
            id_to_token: id -> token
        """
        try:
            vocab_path = self._model.get_path_to_vocab_file()

            with open(vocab_path, "r", encoding="utf-8") as file:
                vocabulary_data = json.load(file)

            if not isinstance(vocabulary_data, dict):
                raise TypeError("The vocabulary file must contain a JSON object.")

            nested_model = vocabulary_data.get("model")
            if isinstance(nested_model, dict) and isinstance(
                nested_model.get("vocab"), dict
            ):
                vocab = nested_model["vocab"]
            else:
                vocab = vocabulary_data

            self.token_to_id.clear()
            self.id_to_token.clear()

            self.number_candidate_ids.clear()
            self.boolean_candidate_ids.clear()
            self.non_quote_token_ids.clear()
            self.quote_token_ids.clear()

            # Helper for BPE character decoding
            unicode_to_byte = {value: key for key, value in _bytes_to_unicode().items()}

            for token_str, token_id in vocab.items():
                token_id = int(token_id)
                try:
                    token_bytes = bytes(
                        unicode_to_byte[character] for character in token_str
                    )
                    decoded = token_bytes.decode("utf-8", errors="replace")
                except (KeyError, ValueError):
                    decoded = token_str

                self.id_to_token[token_id] = decoded
                self.token_to_id[decoded] = token_id

                # Filter for number candidates
                if all(c in "0123456789.-eE+ \t\n,}" for c in decoded):
                    self.number_candidate_ids.append(token_id)

                # Filter for boolean candidates
                if all(c in "truefalse \t\n,}" for c in decoded):
                    self.boolean_candidate_ids.append(token_id)

                # Filter for string quotes
                if '"' in decoded:
                    self.quote_token_ids.append(token_id)
                else:
                    self.non_quote_token_ids.append(token_id)

        except Exception as e:
            raise VocabularyError(f"Failed to load tokenizer vocabulary: {e}") from e

    def encode(self, text: str) -> list[int]:
        """Encode a non-empty prompt into token IDs."""
        if not text.strip():
            raise EmptyPromptError("Input text cannot be empty.")

        result: list[int] = self._model.encode(text)[0].tolist()
        return result

    def get_path_to_vocab_file(self) -> str:
        """Return the public SDK vocabulary path used by the decoder."""
        path: str = self._model.get_path_to_vocab_file()
        return path

    def get_logits(self, input_ids: list[int]) -> list[float]:
        """Return the model logits for the next token."""
        if not input_ids:
            raise EmptyPromptError("Input IDs cannot be empty.")

        try:
            logits: list[float] = self._model.get_logits_from_input_ids(input_ids)
            return logits

        except Exception as e:
            raise InferenceError(f"Failed to get logits from model: {e}") from e
