"""Tests for decoder candidate construction helpers."""

from src.decoder import Decoder
from src.models import (
    FunctionDefinition,
    ParameterDefinition,
    ReturnDefinition,
)


def test_quoted_values_support_mixed_quotes() -> None:
    prompt = "Replace 'cat' in \"I'm a cat\" with 'dog'"

    assert Decoder._quoted_values(prompt) == ["cat", "I'm a cat", "dog"]


def test_regex_candidates_prioritize_matching_categories_and_literals() -> None:
    decoder = object.__new__(Decoder)

    literal_candidates = {
        regex: description
        for _, regex, description in decoder._regex_candidates("Replace the word 'a.b'")
    }
    category_candidates = {
        regex: description
        for _, regex, description in decoder._regex_candidates("Replace all vowels")
    }

    assert set(literal_candidates) == {r"a\.b"}
    assert set(category_candidates) == {"[aeiouAEIOU]"}


def test_regex_candidates_preserve_explicit_regular_expression() -> None:
    decoder = object.__new__(Decoder)

    candidates = decoder._regex_candidates(
        "In 'abc123', replace regex '[0-9]+' with 'X'"
    )

    assert candidates == [
        ("explicit_regex", "[0-9]+", "the regular expression '[0-9]+'")
    ]


def test_replacement_candidates_use_explicit_value_and_named_symbol() -> None:
    decoder = object.__new__(Decoder)

    literal = decoder._replacement_candidates("Replace 'cat' with 'dog'")
    symbol = decoder._replacement_candidates("Replace vowels with asterisks")

    assert literal == [("literal_replacement", "dog", "the literal replacement 'dog'")]
    assert symbol == [("asterisks", "*", "one asterisk symbol")]


def test_exact_value_fast_path_uses_schema_order_for_numbers() -> None:
    decoder = object.__new__(Decoder)
    function = FunctionDefinition(
        name="add",
        description="Add values",
        parameters={
            "a": ParameterDefinition(type="number"),
            "b": ParameterDefinition(type="number"),
        },
        returns=ReturnDefinition(type="number"),
    )

    first = decoder._exact_value_from_prompt(
        "Add -2.5 and 7",
        function,
        "a",
        function.parameters["a"],
    )
    second = decoder._exact_value_from_prompt(
        "Add -2.5 and 7",
        function,
        "b",
        function.parameters["b"],
    )

    assert first == (True, -2.5)
    assert second == (True, 7)


def test_exact_value_fast_path_uses_quoted_source_text() -> None:
    decoder = object.__new__(Decoder)
    function = FunctionDefinition(
        name="substitute",
        description="Replace text",
        parameters={
            "source_string": ParameterDefinition(type="string"),
            "regex": ParameterDefinition(type="string"),
            "replacement": ParameterDefinition(type="string"),
        },
        returns=ReturnDefinition(type="string"),
    )

    result = decoder._exact_value_from_prompt(
        "Replace 'cat' with 'dog' in 'the cat sat here'",
        function,
        "source_string",
        function.parameters["source_string"],
    )

    assert result == (True, "the cat sat here")


def test_exact_value_fast_path_prefers_explicit_source_position() -> None:
    decoder = object.__new__(Decoder)
    function = FunctionDefinition(
        name="substitute",
        description="Replace text",
        parameters={
            "source_string": ParameterDefinition(type="string"),
            "regex": ParameterDefinition(type="string"),
            "replacement": ParameterDefinition(type="string"),
        },
        returns=ReturnDefinition(type="string"),
    )

    result = decoder._exact_value_from_prompt(
        "In 'item-42', replace regex '^item-' with 'product-'",
        function,
        "source_string",
        function.parameters["source_string"],
    )

    assert result == (True, "item-42")


def test_exact_value_fast_path_preserves_explicit_person_name() -> None:
    decoder = object.__new__(Decoder)
    function = FunctionDefinition(
        name="greet",
        description="Greet a person",
        parameters={"name": ParameterDefinition(type="string")},
        returns=ReturnDefinition(type="string"),
    )

    result = decoder._exact_value_from_prompt(
        "Greet Alice",
        function,
        "name",
        function.parameters["name"],
    )

    assert result == (True, "Alice")
