"""
Wrapper for the small language model and tokenizer vocabulary.
"""

import json
from llm_sdk import Small_LLM_Model
from src.errors import (
    EmptyPromptError,
    InferenceError,
    VocabularyError,
)


def bytes_to_unicode() -> dict[int, str]:
    """
    Returns a dictionary mapping bytes to unicode characters.
    """
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    cs_str = [chr(x) for x in cs]
    return dict(zip(bs, cs_str))


class LLM:
    """Wrapper around the llm_sdk."""

    def __init__(self) -> None:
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
        """
        Load the tokenizer vocabulary and create lookup tables.

        Creates:
            token_to_id: token -> id
            id_to_token: id -> token
        """
        try:
            tokenizer_path = self._model.get_path_to_tokenizer_file()

            with open(tokenizer_path, "r", encoding="utf-8") as file:
                tokenizer = json.load(file)

            vocab = tokenizer["model"]["vocab"]

            self.token_to_id.clear()
            self.id_to_token.clear()

            self.number_candidate_ids.clear()
            self.boolean_candidate_ids.clear()
            self.non_quote_token_ids.clear()
            self.quote_token_ids.clear()

            # Helper for BPE character decoding
            u2b = {v: k for k, v in bytes_to_unicode().items()}

            for token_str, token_id in vocab.items():
                token_id = int(token_id)
                try:
                    b = bytes([u2b[c] for c in token_str])
                    decoded = b.decode("utf-8", errors="replace")
                except Exception:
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
            raise VocabularyError(
                f"Failed to load tokenizer vocabulary: {e}"
            ) from e

    def encode(self, text: str) -> list[int]:
        """
        Encode a prompt into token IDs.
        """
        if not text.strip():
            raise EmptyPromptError("Input text cannot be empty.")

        return self._model.encode(text)[0].tolist()

    def get_logits(self, input_ids: list[int]) -> list[float]:
        """
        Return the logits for the next token.
        """
        if not input_ids:
            raise EmptyPromptError("Input IDs cannot be empty.")

        try:
            return self._model.get_logits_from_input_ids(input_ids)

        except Exception as e:
            raise InferenceError(
                f"Failed to get logits from model: {e}"
            ) from e
