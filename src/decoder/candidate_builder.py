"""Build finite semantic candidates from explicit prompt values."""

import re

from src.decoder.exact_value_extractor import ExactValueExtractor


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


def regex_candidates(prompt: str) -> list[Candidate]:
    """Return canonical or explicit regex candidates for a prompt."""
    canonical = list(REGEX_CANDIDATES)
    matches = _named_candidates(canonical, prompt)
    if matches:
        return matches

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

    known = {candidate_value for _, candidate_value, _ in canonical}
    values = [
        value
        for value in ExactValueExtractor.quoted_values(prompt)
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
    matches = _named_candidates(canonical, prompt, singular=True)
    if matches:
        return matches

    value = _capture(prompt, r"\b(?:with|to|using|by)\s+([\"'])(.*?)\1", 2)
    if value:
        return [("literal_replacement", value, f"the literal replacement {value!r}")]

    value = _capture(prompt, r"\b(?:with|to|using|by)\s+([^\s,;]+)")
    if value:
        value = value.rstrip(".?!")
        if value:
            return [
                ("literal_replacement", value, f"the literal replacement {value!r}")
            ]

    values = [
        value
        for value in ExactValueExtractor.quoted_values(prompt)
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
    words = set(re.findall(r"[a-zA-Z]+", prompt.casefold()))
    return [
        candidate
        for candidate in candidates
        if candidate[0] in words
        or (singular and candidate[0].removesuffix("s") in words)
    ]


def _capture(prompt: str, pattern: str, group: int = 1) -> str | None:
    match = re.search(pattern, prompt, flags=re.IGNORECASE)
    return match.group(group) if match and match.group(group) else None


def _compact(value: str) -> bool:
    return len(value) <= 32 and not any(char.isspace() for char in value)


def _labeled_candidates(
    values: list[str],
    used_labels: set[str],
    regex: bool,
) -> list[Candidate]:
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
