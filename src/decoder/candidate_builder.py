"""Build finite semantic candidates from explicit prompt values."""

from decimal import Decimal, InvalidOperation
import re


Candidate = tuple[str, str, str]
REGEX_CANDIDATES: tuple[Candidate, ...] = (
    ("numbers", "[0-9]+", "numbers or consecutive decimal digits"),
    ("vowels", "[aeiouAEIOU]", "uppercase or lowercase vowels"),
    ("spaces", r"\s+", "spaces or whitespace characters"),
    ("letters", "[A-Za-z]+", "alphabetic letters"),
    ("uppercase", "[A-Z]+", "uppercase letters"),
    ("lowercase", "[a-z]+", "lowercase letters"),
    ("punctuation", "[.,!?]+", "common punctuation marks"),
)
REPLACEMENT_CANDIDATES: tuple[Candidate, ...] = (
    ("asterisks", "*", "one asterisk symbol"),
    ("underscores", "_", "one underscore symbol"),
    ("hashes", "#", "one hash symbol"),
    ("dots", ".", "one dot symbol"),
    ("dashes", "-", "one dash symbol"),
    ("slashes", "/", "one slash symbol"),
)


def parameter_candidates(
    prompt: str,
    parameter_name: str,
    parameter_type: str,
) -> list[Candidate]:
    """Build schema-compatible value candidates found in the prompt."""
    if parameter_type in {"number", "integer"}:
        numeric_values = re.findall(
            r"(?<![\w.])-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?",
            prompt,
        )
        if parameter_type == "integer":
            numeric_values = [
                value for value in numeric_values if _is_integral(value)
            ]
        return [
            (f"number_{index}", value, f"numeric value {value!r} from the request")
            for index, value in enumerate(numeric_values, start=1)
        ]

    if parameter_type == "boolean":
        boolean_values = re.findall(
            r"\b(?:true|false)\b", prompt, flags=re.IGNORECASE
        )
        return [
            (value.casefold(), value.casefold(), f"boolean value {value!r}")
            for value in dict.fromkeys(boolean_values)
        ]

    if parameter_type != "string":
        return []

    normalized_name = parameter_name.casefold()
    string_candidates: list[tuple[str, str, str]] = []

    if normalized_name == "template":
        match = re.search(
            r"\bformat\s+template\s*:\s*(.+?)\s*$",
            prompt,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if match:
            return [
                ("complete_template", match.group(1), "complete text after the colon")
            ]

    if normalized_name in {"source", "source_string", "text"}:
        match = re.search(
            r"\b(?:in|from|source(?:\s+string)?|text)\s+([\"'])(.*?)\1",
            prompt,
            flags=re.IGNORECASE,
        )
        if match and match.group(2):
            return [("source_text", match.group(2), "source text in the request")]

    if normalized_name == "query":
        match = re.search(
            r"\b(?:query\s+)?([\"'])(.*?)\1",
            prompt,
            flags=re.IGNORECASE,
        )
        if match and match.group(2):
            return [("query_text", match.group(2), "SQL query in the request")]

    string_candidates.extend(
        (
            f"quoted_{index}",
            value,
            f"quoted value {index}: {value!r}",
        )
        for index, value in enumerate(quoted_values(prompt), start=1)
    )

    if normalized_name == "database":
        match = re.search(
            r"\b([\w-]+)\s+database\b",
            prompt,
            flags=re.IGNORECASE,
        )
        if match:
            return [
                ("database_name", match.group(1), "name before the word database")
            ]

    if normalized_name == "path":
        match = re.search(r"(?:[A-Za-z]:\\|/)[^\s]+", prompt)
        if match:
            return [("file_path", match.group(0), "file path in the request")]

    if normalized_name == "encoding":
        match = re.search(
            r"\b(?:utf|latin|ascii)[-\w]*\b",
            prompt,
            flags=re.IGNORECASE,
        )
        if match:
            return [("encoding_name", match.group(0), "requested encoding")]

    if normalized_name == "name":
        match = re.fullmatch(
            r"\s*(?:greet|welcome)\s+(.+?)\s*[.!?]?\s*",
            prompt,
            flags=re.IGNORECASE,
        )
        if match:
            return [("person_name", match.group(1), "person to greet")]

    return _unique_values(string_candidates)


def regex_candidates(prompt: str) -> list[Candidate]:
    """Return canonical or explicit regex candidates for a prompt."""
    canonical = list(REGEX_CANDIDATES)
    value = _capture(prompt, r"\b(?:regex|pattern)\s+([\"'])(.*?)\1", 2)
    if value:
        return [("explicit_regex", value, f"the regular expression {value!r}")]

    value = _capture(
        prompt,
        r"\b(?:word|occurrences?\s+of)\s+([\"'])(.*?)\1",
        2,
    )
    if value:
        return [("literal_match", re.escape(value), f"the literal text {value!r}")]

    matches = _named_candidates(canonical, prompt)
    if matches:
        return matches

    known = {candidate_value for _, candidate_value, _ in canonical}
    values = [
        value
        for value in quoted_values(prompt)
        if _compact(value) and re.escape(value) not in known
    ]
    dynamic = _labeled_candidates(
        values,
        {label for label, _, _ in canonical},
        regex=True,
    )
    return dynamic or canonical


def replacement_candidates(prompt: str) -> list[Candidate]:
    """Return symbolic or explicit replacement candidates for a prompt."""
    canonical = list(REPLACEMENT_CANDIDATES)
    value = _capture(prompt, r"\b(?:with|to|using|by)\s+([\"'])(.*?)\1", 2)
    if value is not None:
        return [("literal_replacement", value, f"the literal replacement {value!r}")]

    matches = _named_candidates(canonical, prompt, singular=True)
    if matches:
        return matches

    value = _capture(prompt, r"\b(?:with|to|using|by)\s+([^\s,;]+)")
    if value:
        value = value.rstrip(".?!")
        if value:
            return [
                ("literal_replacement", value, f"the literal replacement {value!r}")
            ]

    values = [
        value
        for value in quoted_values(prompt)
        if _compact(value)
    ]
    values.extend(re.findall(r"\b[A-Z][A-Z0-9_-]*\b", prompt))
    canonical.extend(
        _labeled_candidates(
            values,
            {label for label, _, _ in canonical},
            regex=False,
        )
    )
    return canonical


def _named_candidates(
    candidates: list[Candidate],
    prompt: str,
    singular: bool = False,
) -> list[Candidate]:
    """Return candidates whose names are explicitly present in the prompt."""
    words = set(re.findall(r"[a-zA-Z]+", prompt.casefold()))
    return [
        candidate
        for candidate in candidates
        if candidate[0] in words
        or (singular and candidate[0].removesuffix("s") in words)
    ]


def _capture(prompt: str, pattern: str, group: int = 1) -> str | None:
    """Return one captured prompt group when the pattern matches."""
    match = re.search(pattern, prompt, flags=re.IGNORECASE)
    return match.group(group) if match else None


def quoted_values(prompt: str) -> list[str]:
    """Return single- and double-quoted prompt values, including empty ones."""
    pattern = re.compile(r"([\"'])(.*?)(?<!\\)\1")
    return [match.group(2) for match in pattern.finditer(prompt)]


def _is_integral(value: str) -> bool:
    """Return whether numeric text represents an integral value."""
    try:
        number = Decimal(value)
    except InvalidOperation:
        return False
    return number == number.to_integral_value()


def _unique_values(candidates: list[Candidate]) -> list[Candidate]:
    """Remove duplicate candidate values while preserving their order."""
    unique: list[Candidate] = []
    seen: set[str] = set()
    for candidate in candidates:
        if candidate[1] not in seen:
            unique.append(candidate)
            seen.add(candidate[1])
    return unique


def _compact(value: str) -> bool:
    """Return whether a value is short enough for a literal candidate."""
    return len(value) <= 32 and not any(char.isspace() for char in value)


def _labeled_candidates(
    values: list[str],
    used_labels: set[str],
    regex: bool,
) -> list[Candidate]:
    """Convert literal values into uniquely labeled semantic candidates."""
    candidates: list[Candidate] = []
    for index, value in enumerate(values, start=1):
        normalized = re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_").lower()
        label = normalized or f"literal_{index}"
        if len(label) > 32 or label in used_labels:
            label = f"literal_{index}"
        candidate_value = re.escape(value) if regex else value
        description = (
            f"the literal text {value!r}"
            if regex
            else f"the literal replacement {value!r}"
        )
        candidates.append((label, candidate_value, description))
        used_labels.add(label)
    return candidates
