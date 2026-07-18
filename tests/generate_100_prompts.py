import json

cases = []

# 1. fn_greet
cases.append({
    "prompt": "Greet Alice",
    "expected_function": "fn_greet",
    "expected_parameters": {"name": "Alice"}
})
cases.append({
    "prompt": "Greet Bob",
    "expected_function": "fn_greet",
    "expected_parameters": {"name": "Bob"}
})
cases.append({
    "prompt": "Greet Charlie",
    "expected_function": "fn_greet",
    "expected_parameters": {"name": "Charlie"}
})
cases.append({
    "prompt": "Greet Mallory",
    "expected_function": "fn_greet",
    "expected_parameters": {"name": "Mallory"}
})
cases.append({
    "prompt": "Greet Eve",
    "expected_function": "fn_greet",
    "expected_parameters": {"name": "Eve"}
})
cases.append({
    "prompt": "Greet Oscar",
    "expected_function": "fn_greet",
    "expected_parameters": {"name": "Oscar"}
})

# 2. fn_add_numbers
cases.append({
    "prompt": "What is the sum of 10 and 20?",
    "expected_function": "fn_add_numbers",
    "expected_parameters": {"a": 10.0, "b": 20.0}
})
cases.append({
    "prompt": "Add 999 and 1",
    "expected_function": "fn_add_numbers",
    "expected_parameters": {"a": 999.0, "b": 1.0}
})
cases.append({
    "prompt": "Calculate the sum of 45 and 78",
    "expected_function": "fn_add_numbers",
    "expected_parameters": {"a": 45.0, "b": 78.0}
})
cases.append({
    "prompt": "What is the sum of -5 and 12?",
    "expected_function": "fn_add_numbers",
    "expected_parameters": {"a": -5.0, "b": 12.0}
})
cases.append({
    "prompt": "Add 3.5 and 2.5",
    "expected_function": "fn_add_numbers",
    "expected_parameters": {"a": 3.5, "b": 2.5}
})
cases.append({
    "prompt": "What is the sum of 1000000 and 250000?",
    "expected_function": "fn_add_numbers",
    "expected_parameters": {"a": 1000000.0, "b": 250000.0}
})

# 3. fn_get_square_root
cases.append({
    "prompt": "What is the square root of 25?",
    "expected_function": "fn_get_square_root",
    "expected_parameters": {"a": 25.0}
})
cases.append({
    "prompt": "Calculate the square root of 256",
    "expected_function": "fn_get_square_root",
    "expected_parameters": {"a": 256.0}
})
cases.append({
    "prompt": "Find the square root of 1024",
    "expected_function": "fn_get_square_root",
    "expected_parameters": {"a": 1024.0}
})
cases.append({
    "prompt": "What is the square root of 0?",
    "expected_function": "fn_get_square_root",
    "expected_parameters": {"a": 0.0}
})
cases.append({
    "prompt": "Calculate the square root of 2.25",
    "expected_function": "fn_get_square_root",
    "expected_parameters": {"a": 2.25}
})

# 4. fn_substitute_string_with_regex
cases.append({
    "prompt": "Replace all digits in 'abc123xyz456' with X",
    "expected_function": "fn_substitute_string_with_regex",
    "expected_parameters": {"source_string": "abc123xyz456", "regex": "[0-9]", "replacement": "X"}
})
cases.append({
    "prompt": "Replace all spaces in 'hello world from python' with _",
    "expected_function": "fn_substitute_string_with_regex",
    "expected_parameters": {"source_string": "hello world from python", "regex": " ", "replacement": "_"}
})
cases.append({
    "prompt": "Replace all vowels in 'Artificial Intelligence' with *",
    "expected_function": "fn_substitute_string_with_regex",
    "expected_parameters": {"source_string": "Artificial Intelligence", "regex": "[aeiouAEIOU]", "replacement": "*"}
})
cases.append({
    "prompt": "Substitute all occurrences of 'cat' with 'dog' in the string 'cat cat cat'",
    "expected_function": "fn_substitute_string_with_regex",
    "expected_parameters": {"source_string": "cat cat cat", "regex": "cat", "replacement": "dog"}
})
cases.append({
    "prompt": "Substitute all occurrences of 'foo' with 'bar' in the string 'foo foo baz foo'",
    "expected_function": "fn_substitute_string_with_regex",
    "expected_parameters": {"source_string": "foo foo baz foo", "regex": "foo", "replacement": "bar"}
})
cases.append({
    "prompt": "Substitute all occurrences of '[0-9]' with '#' in the string 'Phone 123-456'",
    "expected_function": "fn_substitute_string_with_regex",
    "expected_parameters": {"source_string": "Phone 123-456", "regex": "[0-9]", "replacement": "#"}
})
cases.append({
    "prompt": "Replace all punctuation in 'Hello, world! How are you?' with '.'",
    "expected_function": "fn_substitute_string_with_regex",
    "expected_parameters": {"source_string": "Hello, world! How are you?", "regex": "[.,!?]", "replacement": "."}
})

# 5. fn_reverse_string
cases.append({
    "prompt": "Reverse the string 'OpenAI'",
    "expected_function": "fn_reverse_string",
    "expected_parameters": {"s": "OpenAI"}
})
cases.append({
    "prompt": "Reverse the string 'Python'",
    "expected_function": "fn_reverse_string",
    "expected_parameters": {"s": "Python"}
})
cases.append({
    "prompt": "Reverse the string '123456789'",
    "expected_function": "fn_reverse_string",
    "expected_parameters": {"s": "123456789"}
})
cases.append({
    "prompt": "Reverse the string 'racecar'",
    "expected_function": "fn_reverse_string",
    "expected_parameters": {"s": "racecar"}
})
cases.append({
    "prompt": "Reverse the string 'Hello, World!'",
    "expected_function": "fn_reverse_string",
    "expected_parameters": {"s": "Hello, World!"}
})
cases.append({
    "prompt": "Reverse the string '42 Porto'",
    "expected_function": "fn_reverse_string",
    "expected_parameters": {"s": "42 Porto"}
})

# Save to expected.json
with open("tests/data/expected.json", "w", encoding="utf-8") as f:
    json.dump(cases, f, indent=4, ensure_ascii=False)

print(f"Generated {len(cases)} prompts to tests/data/expected.json")
