"""Tests for command-line options."""

import sys

import pytest

from src.cli import parse_args


def test_trace_is_disabled_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "argv", ["call-me-maybe"])

    args = parse_args()

    assert args.trace is False


def test_trace_flag_enables_terminal_observation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "argv", ["call-me-maybe", "--trace"])

    args = parse_args()

    assert args.trace is True
