"""Tests for constrained-generation observation hooks."""

from src.decoder.constrained_generator import ConstrainedValueGenerator
from src.decoder.generation_trace import GenerationStep
from src.models import FunctionDefinition, ParameterDefinition, ReturnDefinition


class FakeLLM:
    """Provide deterministic quote, text, quote, and separator logits."""

    def __init__(self) -> None:
        self.id_to_token = {0: '"', 1: "a", 2: "}"}
        self.number_candidate_ids: list[int] = []
        self.boolean_candidate_ids: list[int] = []
        self._next_tokens = iter((0, 1, 0, 2))

    def encode(self, text: str) -> list[int]:
        """Return a non-empty stand-in context."""
        del text
        return [0]

    def get_logits(self, input_ids: list[int]) -> list[float]:
        """Prefer the next deterministic token."""
        del input_ids
        preferred = next(self._next_tokens)
        logits = [-100.0, -100.0, -100.0]
        logits[preferred] = 100.0
        return logits


class NoValidTokenLLM:
    """Expose only a separator, which cannot start a JSON string."""

    def __init__(self) -> None:
        self.id_to_token = {0: "}"}
        self.number_candidate_ids: list[int] = []
        self.boolean_candidate_ids: list[int] = []

    def encode(self, text: str) -> list[int]:
        """Return a non-empty stand-in context."""
        del text
        return [0]

    def get_logits(self, input_ids: list[int]) -> list[float]:
        """Return a score for the unusable separator token."""
        del input_ids
        return [1.0]


def test_generator_emits_trace_event_for_each_consumed_token() -> None:
    events: list[GenerationStep] = []
    generator = ConstrainedValueGenerator(  # type: ignore[arg-type]
        FakeLLM(),
        observer=events.append,
    )
    function = FunctionDefinition(
        name="echo",
        description="Echo text",
        parameters={"text": ParameterDefinition(type="string")},
        returns=ReturnDefinition(type="string"),
    )

    value = generator.generate(
        "Echo a",
        function,
        "text",
        function.parameters["text"],
        {},
    )

    assert value == "a"
    assert [event.step for event in events] == [1, 2, 3]
    assert [event.token_text for event in events] == ['"', "a", '"']
    assert events[-1].value_text == '"a"'


def test_generator_recovers_when_no_valid_token_exists() -> None:
    generator = ConstrainedValueGenerator(  # type: ignore[arg-type]
        NoValidTokenLLM()
    )
    function = FunctionDefinition(
        name="echo",
        description="Echo text",
        parameters={"text": ParameterDefinition(type="string")},
        returns=ReturnDefinition(type="string"),
    )

    value = generator.generate(
        "Echo text",
        function,
        "text",
        function.parameters["text"],
        {},
    )

    assert value == "... [MAX_TOKENS]"
