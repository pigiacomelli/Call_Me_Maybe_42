"""Define trace events emitted during constrained value generation."""

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class GenerationStep:
    """Describe one accepted token in a constrained generation."""

    parameter_name: str
    step: int
    token_id: int
    token_text: str
    value_text: str
    valid_token_count: int


GenerationObserver = Callable[[GenerationStep], None]
