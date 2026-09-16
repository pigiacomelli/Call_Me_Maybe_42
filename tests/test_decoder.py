"""Tests for decoder candidate construction helpers."""

import pytest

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
    assert second == (True, 7.0)
    assert isinstance(second[1], float)


def test_exact_value_fast_path_preserves_integer_schema_type() -> None:
    decoder = object.__new__(Decoder)
    function = FunctionDefinition(
        name="compound_interest",
        description="Calculate compound interest",
        parameters={
            "principal": ParameterDefinition(type="number"),
            "rate": ParameterDefinition(type="number"),
            "years": ParameterDefinition(type="integer"),
        },
        returns=ReturnDefinition(type="number"),
    )

    principal = decoder._exact_value_from_prompt(
        "Calculate interest on 1000 at 0.05 for 23 years",
        function,
        "principal",
        function.parameters["principal"],
    )
    years = decoder._exact_value_from_prompt(
        "Calculate interest on 1000 at 0.05 for 23 years",
        function,
        "years",
        function.parameters["years"],
    )

    assert principal == (True, 1000.0)
    assert isinstance(principal[1], float)
    assert years == (True, 23)
    assert isinstance(years[1], int)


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


def test_exact_value_fast_path_extracts_database_name() -> None:
    decoder = object.__new__(Decoder)
    function = FunctionDefinition(
        name="execute_query",
        description="Execute a query",
        parameters={
            "query": ParameterDefinition(type="string"),
            "database": ParameterDefinition(type="string"),
        },
        returns=ReturnDefinition(type="string"),
    )

    result = decoder._exact_value_from_prompt(
        "Run the query 'SELECT 1' on the system database",
        function,
        "database",
        function.parameters["database"],
    )

    assert result == (True, "system")


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("Format template: Hello {user}'s profile!", "Hello {user}'s profile!"),
        ('Format template: Say "hello" to {name}', 'Say "hello" to {name}'),
    ],
)
def test_exact_value_fast_path_preserves_complete_template(
    prompt: str,
    expected: str,
) -> None:
    decoder = object.__new__(Decoder)
    function = FunctionDefinition(
        name="format_template",
        description="Format a template",
        parameters={"template": ParameterDefinition(type="string")},
        returns=ReturnDefinition(type="string"),
    )

    result = decoder._exact_value_from_prompt(
        prompt,
        function,
        "template",
        function.parameters["template"],
    )

    assert result == (True, expected)
