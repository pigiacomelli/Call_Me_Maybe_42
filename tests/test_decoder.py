"""Tests for decoder candidate construction helpers."""

from src.decoder.candidate_builder import (
    parameter_candidates,
    quoted_values,
    regex_candidates,
    replacement_candidates,
)


def test_quoted_values_support_mixed_quotes() -> None:
    prompt = "Replace 'cat' in \"I'm a cat\" with 'dog'"

    assert quoted_values(prompt) == [
        "cat",
        "I'm a cat",
        "dog",
    ]


def test_quoted_values_preserve_empty_string() -> None:
    assert quoted_values("Reverse the string ''") == [""]


def test_parameter_candidates_preserve_empty_string() -> None:
    candidates = parameter_candidates(
        "Reverse the string ''",
        "s",
        "string",
    )

    assert candidates == [("quoted_1", "", "quoted value 1: ''")]


def test_regex_candidates_prioritize_matching_categories_and_literals() -> None:
    literal_candidates = {
        regex: description
        for _, regex, description in regex_candidates("Replace the word 'a.b'")
    }
    category_candidates = {
        regex: description
        for _, regex, description in regex_candidates("Replace all vowels")
    }

    assert set(literal_candidates) == {r"a\.b"}
    assert set(category_candidates) == {"[aeiouAEIOU]"}


def test_regex_candidates_preserve_explicit_regular_expression() -> None:
    candidates = regex_candidates(
        "In 'abc123', replace regex '[0-9]+' with 'X'"
    )

    assert candidates == [
        ("explicit_regex", "[0-9]+", "the regular expression '[0-9]+'")
    ]


def test_replacement_candidates_use_explicit_value_and_named_symbol() -> None:
    literal = replacement_candidates("Replace 'cat' with 'dog'")
    symbol = replacement_candidates("Replace vowels with asterisks")

    assert literal == [("literal_replacement", "dog", "the literal replacement 'dog'")]
    assert symbol == [("asterisks", "*", "one asterisk symbol")]


def test_parameter_candidates_preserve_numbers_and_integer_types() -> None:
    prompt = "Calculate interest on 1234567.89 at 0.0375 for 23 years"

    numbers = parameter_candidates(prompt, "principal", "number")
    integers = parameter_candidates(prompt, "years", "integer")

    assert [value for _, value, _ in numbers] == ["1234567.89", "0.0375", "23"]
    assert [value for _, value, _ in integers] == ["23"]


def test_parameter_candidates_preserve_complete_template() -> None:
    candidates = parameter_candidates(
        'Format template: Say "hello" to {name}',
        "template",
        "string",
    )

    assert candidates[0][1] == 'Say "hello" to {name}'


def test_parameter_candidates_use_explicit_source_position() -> None:
    candidates = parameter_candidates(
        "Replace 'cat' with 'dog' in 'the cat sat here'",
        "source_string",
        "string",
    )

    assert candidates == [
        ("source_text", "the cat sat here", "source text in the request")
    ]


def test_parameter_candidates_find_path_encoding_and_database() -> None:
    path_prompt = "Read C:\\Users\\john\\config.ini with latin-1 encoding"
    database_prompt = "Run 'SELECT 1' on the system database"

    path = parameter_candidates(path_prompt, "path", "string")
    encoding = parameter_candidates(path_prompt, "encoding", "string")
    database = parameter_candidates(database_prompt, "database", "string")

    assert any(value == r"C:\Users\john\config.ini" for _, value, _ in path)
    assert any(value == "latin-1" for _, value, _ in encoding)
    assert any(value == "system" for _, value, _ in database)


def test_source_words_cannot_override_explicit_pattern_or_empty_replacement() -> None:
    prompt = "Replace regex '[0-9]+' with '' in 'vowels 123'"
    assert [value for _, value, _ in regex_candidates(prompt)] == ["[0-9]+"]
    assert [value for _, value, _ in replacement_candidates(prompt)] == [""]
