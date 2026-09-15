"""Generate the deterministic 100-case benchmark dataset."""

import json
from pathlib import Path
from typing import Any


DATA_DIR = Path(__file__).parent / "data"


def _case(
    prompt: str,
    function: str,
    parameters: dict[str, object],
) -> dict[str, Any]:
    """Build one expected benchmark case."""

    return {
        "prompt": prompt,
        "expected_function": function,
        "expected_parameters": parameters,
    }


def build_cases() -> list[dict[str, Any]]:
    """Return 100 cases covering every function in the demo schema."""

    cases: list[dict[str, Any]] = []

    names = [
        "Alice",
        "Bob",
        "Charlie",
        "Diana",
        "Eve",
        "Frank",
        "Grace",
        "Heidi",
        "Ivan",
        "Judy",
        "Mallory",
        "Niaj",
        "Olivia",
        "Peggy",
        "Rupert",
        "Sybil",
        "Trent",
        "Uma",
        "Victor",
        "Wendy",
    ]
    for name in names:
        cases.append(_case(f"Greet {name}", "fn_greet", {"name": name}))

    additions = [
        (2, 3),
        (10, 20),
        (265, 345),
        (-5, 12),
        (3.5, 2.5),
        (0, 0),
        (999, 1),
        (1000000, 250000),
        (-20, -22),
        (0.25, 0.75),
        (42, 58),
        (17, 19),
        (1234, 5678),
        (-1.5, 4.25),
        (81, 9),
        (7.125, 2.875),
        (500, -125),
        (64, 36),
        (100.5, 99.5),
        (-999, 1000),
    ]
    for left, right in additions:
        cases.append(
            _case(
                f"Add {left} and {right}",
                "fn_add_numbers",
                {"a": float(left), "b": float(right)},
            )
        )

    square_roots = [
        0,
        1,
        2.25,
        4,
        9,
        16,
        25,
        36,
        49,
        64,
        81,
        100,
        121,
        144,
        169,
        196,
        225,
        256,
        625,
        1024,
    ]
    for value in square_roots:
        cases.append(
            _case(
                f"Calculate the square root of {value}",
                "fn_get_square_root",
                {"a": float(value)},
            )
        )

    strings = [
        "OpenAI",
        "Python",
        "hello",
        "world",
        "123456789",
        "racecar",
        "Hello, World!",
        "42 Porto",
        "Call Me Maybe",
        "a b c",
        "UPPERCASE",
        "mixedCase",
        "with-dashes",
        "under_score",
        "dots...",
        "Question?",
        "Café",
        "two words",
        " leading",
        "trailing ",
    ]
    for value in strings:
        cases.append(
            _case(
                f"Reverse the string '{value}'",
                "fn_reverse_string",
                {"s": value},
            )
        )

    substitutions = [
        ("abc123xyz456", "[0-9]", "X"),
        ("hello world", " ", "_"),
        ("Artificial Intelligence", "[aeiouAEIOU]", "*"),
        ("cat cat cat", "cat", "dog"),
        ("foo foo baz foo", "foo", "bar"),
        ("Phone 123-456", "[0-9]", "#"),
        ("Hello, world!", "[.,!]", "."),
        ("AAABBB", "A+", "a"),
        ("item-42", "^item-", "product-"),
        ("2026-09-14", "-", "/"),
        ("one two three", "\\s+", "-"),
        ("abcDEF", "[A-Z]", "x"),
        ("file.txt", "\\.txt$", ".md"),
        ("banana", "a", "o"),
        ("red green blue", "green", "amber"),
        ("user@example.com", "@", " at "),
        ("001122", "0+", "zero"),
        ("path/to/file", "/", "::"),
        ("yes YES Yes", "(?i)yes", "no"),
        ("a---b", "-+", "-"),
    ]
    for source, regex, replacement in substitutions:
        prompt = f"In '{source}', replace regex '{regex}' with '{replacement}'"
        cases.append(
            _case(
                prompt,
                "fn_substitute_string_with_regex",
                {
                    "source_string": source,
                    "regex": regex,
                    "replacement": replacement,
                },
            )
        )

    if len(cases) != 100:
        raise RuntimeError(f"Expected 100 cases, generated {len(cases)}.")

    return cases


def main() -> None:
    """Write expected results and prompt-only benchmark input."""

    cases = build_cases()
    prompts = [{"prompt": case["prompt"]} for case in cases]
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "expected.json").write_text(
        json.dumps(cases, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (DATA_DIR / "test_input.json").write_text(
        json.dumps(prompts, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Generated {len(cases)} benchmark cases in {DATA_DIR}.")


if __name__ == "__main__":
    main()
