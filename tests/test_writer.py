import pytest
import json
import sys
from pathlib import Path

# Monkey-patch src.errors
import src.errors
class WriterError(Exception): pass
src.errors.WriterError = WriterError

from src.writer import Writer

def test_writer_correct_write(tmp_path):
    output_file = tmp_path / "output.json"
    data = [{"prompt": "test", "name": "test_func", "parameters": {}}]
    
    Writer.write(str(output_file), data)
    
    assert output_file.exists()
    content = json.loads(output_file.read_text(encoding="utf-8"))
    assert content == data

def test_writer_nonexistent_directory():
    with pytest.raises(WriterError):
        Writer.write("/nonexistent/directory/path/output.json", [])
