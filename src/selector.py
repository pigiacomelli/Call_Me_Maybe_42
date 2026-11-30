"""Select a function through token-level constrained LLM decoding."""

from src.models import FunctionDefinition


from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.llm import LLM


class Selector:
    """Choose one supplied function using only LLM logits."""

    def __init__(self, llm: "LLM") -> None:
        """Store the language-model wrapper used for selection."""
        self._llm = llm

    def _build_prompt(
        self,
        prompt: str,
        functions: list[FunctionDefinition],
    ) -> str:
        """Build the natural-language context used for function selection."""
        lines = []

        lines.append("You are a function selector.")
        lines.append("Choose exactly one function that best matches the user request.")
        lines.append("Return ONLY the function name.")
        lines.append("")

        lines.append("Available functions:")
        lines.append("")

        for function in functions:
            lines.append(f"Name: {function.name}")
            lines.append(f"Description: {function.description}")

            parameters = []

            for name, parameter in function.parameters.items():
                parameters.append(f"{name}: {parameter.type}")

            if parameters:
                lines.append(f"Parameters: {', '.join(parameters)}")

            lines.append("")

        lines.append("User request:")
        lines.append(prompt)
        lines.append("")
        lines.append("Function name:")

        return "\n".join(lines)

    def _tokenize_functions(
        self,
        functions: list[FunctionDefinition],
    ) -> list[dict]:
        """Encode every allowed function name into its token sequence."""
        tokenized_functions = []

        for function in functions:
            tokenized_functions.append(
                {
                    "name": function.name,
                    "token_ids": self._llm.encode(function.name),
                }
            )

        return tokenized_functions

    def _get_valid_tokens(
        self,
        generated_ids: list[int],
        tokenized_functions: list[dict],
    ) -> set[int]:
        """Return tokens that preserve at least one function-name prefix."""
        valid_tokens = set()

        for function in tokenized_functions:
            token_ids = function["token_ids"]

            if token_ids[: len(generated_ids)] == generated_ids:
                if len(token_ids) > len(generated_ids):
                    valid_tokens.add(token_ids[len(generated_ids)])

        return valid_tokens

    def _select_next_token(
        self,
        logits: list[float],
        valid_tokens: set[int],
    ) -> int:
        """Return the highest-logit token among the allowed token IDs."""
        best_token = None
        best_logit = float("-inf")

        for token in valid_tokens:
            if logits[token] > best_logit:
                best_logit = logits[token]
                best_token = token

        if best_token is None:
            raise ValueError("No valid token found")
        return best_token

    def _is_complete_function(
        self,
        generated_ids: list[int],
        tokenized_functions: list[dict],
    ) -> bool:
        """Return whether generated IDs equal an allowed function name."""
        for function in tokenized_functions:
            if generated_ids == function["token_ids"]:
                return True

        return False

    def _generate_function_name(
        self,
        context: str,
        tokenized_functions: list[dict],
    ) -> str:
        """Generate exactly one name from the supplied candidate functions."""
        input_ids = self._llm.encode(context)
        generated_ids: list[int] = []

        while True:
            valid_tokens = self._get_valid_tokens(
                generated_ids,
                tokenized_functions,
            )

            if self._is_complete_function(generated_ids, tokenized_functions):
                if not valid_tokens:
                    break
                # A newline ends the function name in the selection prompt.
                stop = self._llm.encode("\n")[0]
                logits = self._llm.get_logits(input_ids)
                if logits[stop] >= max(logits[token] for token in valid_tokens):
                    break

            if not valid_tokens:
                raise ValueError("No function-name continuation is available.")

            if len(valid_tokens) == 1:
                next_token = next(iter(valid_tokens))
            else:
                logits = self._llm.get_logits(input_ids)
                next_token = self._select_next_token(
                    logits,
                    valid_tokens,
                )

            input_ids.append(next_token)
            generated_ids.append(next_token)

        for function in tokenized_functions:
            if generated_ids == function["token_ids"]:
                return str(function["name"])

        return ""

    def select(
        self,
        prompt: str,
        functions: list[FunctionDefinition],
    ) -> FunctionDefinition:
        """Use constrained LLM decoding to select the best matching function."""
        if not functions:
            raise ValueError("Function list is empty.")

        context = self._build_prompt(
            prompt,
            functions,
        )

        tokenized_functions = self._tokenize_functions(
            functions,
        )

        function_name = self._generate_function_name(
            context,
            tokenized_functions,
        )

        for function in functions:
            if function.name == function_name:
                return function

        raise ValueError(f"Function '{function_name}' not found.")
