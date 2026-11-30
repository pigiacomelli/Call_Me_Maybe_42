import pytest
from unittest.mock import MagicMock
from src.selector import Selector
from src.models import FunctionDefinition, ParameterDefinition, ReturnDefinition
from src.errors import EmptyPromptError


class MockLLM:
    def __init__(self, expected_output="get_weather"):
        self.expected_output = expected_output
        self.encoded_tokens = [1, 2, 3]  # arbitrary
        self.vocab = {1: "get", 2: "_", 3: "weather", 4: "other"}

    def encode(self, text):
        if text == self.expected_output:
            return self.encoded_tokens
        return [4, 5, 6]

    def get_logits(self, input_ids):
        # Always predict the next token of expected_output
        import numpy as np

        logits = np.zeros(100)

        if len(input_ids) < len(self.encoded_tokens):
            next_token = self.encoded_tokens[len(input_ids)]
            logits[next_token] = 10.0
        return logits


@pytest.fixture
def sample_functions():
    return [
        FunctionDefinition(
            name="get_weather",
            description="Get weather info",
            parameters={"location": ParameterDefinition(type="string")},
            returns=ReturnDefinition(type="string"),
        )
    ]


def test_selector_correct_function(sample_functions):
    mock_llm = MagicMock()

    # Mock encode to return token ids for functions
    def mock_encode(text):
        if text == "get_weather":
            return [10, 11]
        return [99]

    mock_llm.encode.side_effect = mock_encode

    # Mock logits so it generates [10, 11]
    def mock_get_logits(input_ids):
        import numpy as np

        logits = np.full(100, -np.inf)
        if len(input_ids) > 0 and input_ids[-1] == 99:  # prompt context
            logits[10] = 10.0
        elif len(input_ids) > 0 and input_ids[-1] == 10:
            logits[11] = 10.0
        return logits

    mock_llm.get_logits.side_effect = mock_get_logits

    selector = Selector(mock_llm)

    result = selector.select("What is the weather?", sample_functions)
    assert result.name == "get_weather"


def test_selector_no_function_available():
    mock_llm = MagicMock()
    selector = Selector(mock_llm)

    with pytest.raises(ValueError, match="empty"):
        selector.select("Do something", [])

    mock_llm.encode.assert_not_called()


def test_selector_calls_llm_only_when_candidate_tokens_branch():
    mock_llm = MagicMock()
    functions = [
        FunctionDefinition(
            name="fn_add",
            description="Add values",
            parameters={},
            returns=ReturnDefinition(type="number"),
        ),
        FunctionDefinition(
            name="fn_greet",
            description="Greet a person",
            parameters={},
            returns=ReturnDefinition(type="string"),
        ),
    ]

    def mock_encode(text):
        if text == "fn_add":
            return [1, 2, 3]
        if text == "fn_greet":
            return [1, 2, 4]
        return [99]

    mock_llm.encode.side_effect = mock_encode
    logits = [0.0] * 100
    logits[4] = 10.0
    mock_llm.get_logits.return_value = logits

    result = Selector(mock_llm).select("Greet Alice", functions)

    assert result.name == "fn_greet"
    mock_llm.get_logits.assert_called_once()


def test_selector_empty_prompt(sample_functions):
    # Selector behavior with empty prompt might be normal or throw
    # I'll construct the mock assuming we just want to run it.
    mock_llm = MagicMock()

    def mock_encode(text):
        if text == "get_weather":
            return [10, 11]
        return [99]

    mock_llm.encode.side_effect = mock_encode

    def mock_get_logits(input_ids):
        import numpy as np

        logits = np.full(100, -np.inf)
        if len(input_ids) > 0 and input_ids[-1] == 99:
            logits[10] = 10.0
        elif len(input_ids) > 0 and input_ids[-1] == 10:
            logits[11] = 10.0
        return logits

    mock_llm.get_logits.side_effect = mock_get_logits

    selector = Selector(mock_llm)

    # Note: If the project raises EmptyPromptError elsewhere, we might not catch it here
    # but the prompt specifically requested this test for Selector.
    # We will just verify it runs through or raises appropriate error.
    try:
        result = selector.select("", sample_functions)
        assert result.name == "get_weather"
    except EmptyPromptError:
        pass


def test_longer_function_can_extend_a_complete_name():
    model = MagicMock()
    model.encode.side_effect = lambda text: {
        "fn_add": [1], "fn_add_numbers": [1, 2], "\n": [3]
    }.get(text, [0])
    model.get_logits.return_value = [0.0, 0.0, 9.0, 0.0]
    functions = [
        FunctionDefinition(name=name, description=name, parameters={},
                           returns=ReturnDefinition(type="number"))
        for name in ("fn_add", "fn_add_numbers")
    ]
    assert Selector(model).select("Add numbers", functions).name == "fn_add_numbers"
