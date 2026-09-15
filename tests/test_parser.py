import pytest

from src.errors import FileReadError, InvalidJsonError, InvalidSchemaError
from src.parser import Parser


def test_load_functions_file_not_found():
    with pytest.raises(FileReadError):
        Parser.load_functions("nonexistent_file.json")


def test_load_functions_invalid_json(tmp_path):
    invalid_json = tmp_path / "invalid.json"
    invalid_json.write_text("{invalid_json:")
    with pytest.raises(InvalidJsonError):
        Parser.load_functions(str(invalid_json))


def test_load_functions_valid_json(tmp_path):
    valid_json = tmp_path / "valid.json"
    valid_json.write_text("""
    [
        {
            "name": "get_weather",
            "description": "Get weather info",
            "parameters": {
                "location": {"type": "string"}
            },
            "returns": {"type": "string"}
        }
    ]
    """)
    functions = Parser.load_functions(str(valid_json))
    assert len(functions) == 1
    assert functions[0].name == "get_weather"


def test_load_prompts_file_not_found():
    with pytest.raises(FileReadError):
        Parser.load_prompts("nonexistent_file.json")


def test_load_prompts_invalid_json(tmp_path):
    invalid_json = tmp_path / "invalid.json"
    invalid_json.write_text("{invalid_json:")
    with pytest.raises(InvalidJsonError):
        Parser.load_prompts(str(invalid_json))


def test_load_prompts_valid_json(tmp_path):
    valid_json = tmp_path / "valid.json"
    valid_json.write_text("""
    [
        {"prompt": "What is the weather in Tokyo?"}
    ]
    """)
    prompts = Parser.load_prompts(str(valid_json))
    assert len(prompts) == 1
    assert prompts[0].prompt == "What is the weather in Tokyo?"


def test_load_prompts_invalid_schema(tmp_path):
    invalid_schema = tmp_path / "invalid-schema.json"
    invalid_schema.write_text('[{"wrong_key": "value"}]')

    with pytest.raises(InvalidSchemaError):
        Parser.load_prompts(str(invalid_schema))
