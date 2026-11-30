"""Define trace events emitted during constrained value generation."""

import sys
from pydantic.dataclasses import dataclass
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


@dataclass(frozen=True)
class TraceMessage:
    """Describe a high-level generation decision."""

    text: str


GenerationEvent = GenerationStep | TraceMessage
GenerationObserver = Callable[[GenerationEvent], None]


def print_generation_event(event: GenerationEvent) -> None:
    """Print one readable generation event to the terminal."""
    if isinstance(event, TraceMessage):
        print(f"[trace] {event.text}", file=sys.stderr)
        return

    print(
        "[trace] "
        f"parameter={event.parameter_name} "
        f"step={event.step} "
        f"token_id={event.token_id} "
        f"token={event.token_text!r} "
        f"value={event.value_text!r} "
        f"valid_tokens={event.valid_token_count}",
        file=sys.stderr,
    )
