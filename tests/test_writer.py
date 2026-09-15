"""Tests for JSON result writing."""

import json
from pathlib import Path

import pytest

from src.errors import WriterError
from src.writer import Writer


def test_writer_creates_parent_and_writes_json(tmp_path: Path) -> None:
    output_file = tmp_path / "nested" / "output.json"
    data = [{"prompt": "test", "name": "test_func", "parameters": {}}]

    Writer.write(str(output_file), data)

    content = json.loads(output_file.read_text(encoding="utf-8"))
    assert content == data


def test_writer_wraps_operating_system_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_open(*args: object, **kwargs: object) -> None:
        raise OSError("simulated write failure")

    monkeypatch.setattr(Path, "open", fail_open)

    with pytest.raises(WriterError, match="Failed to write output file"):
        Writer.write(str(tmp_path / "output.json"), [])
