# Call Me Maybe: Constrained Decoding for LLM Function Calling

A lightweight, robust, and dependency-optimized function-calling pipeline using a `Qwen 0.6B` causal language model. This project achieves structured JSON function-calling outputs by manually masking the model's output logits at each step based on a custom JSON prefix state machine.

## Project Overview

State-of-the-art LLMs can generate structured tool calls, but smaller models (under 1B parameters) struggle to consistently adhere to strict syntax rules. Instead of using external heavy dependencies (like Outlines or Guidance), this project implements:
1. A state-aware JSON prefix parser that determines what token types are permitted at any generation stage.
2. A vocabulary classification mapping that groups GPT-2 BPE tokens by type (numeric, boolean, strings, literal) for O(1) matching.
3. An active logit-masking decoder loop that constrains token selection strictly to grammatically valid options.
4. Pydantic validation that checks name consistency and parameter type definitions post-generation.

---

## Architectural Layout

```
.
├── data
│   ├── input
│   │   ├── function_calling_tests.json   # Test prompts
│   │   └── functions_definition.json     # Predefined schemas
│   └── output
│       └── function_calling_results.json # Generated outputs
├── llm_sdk                               # Causal LM wrapper library
├── src
│   ├── __init__.py                       # Package definition
│   ├── __main__.py                       # Package entry point
│   ├── cli.py                            # CommandLine interface logic
│   ├── decoder.py                        # ConstrainedDecoder & state machine
│   ├── errors.py                         # Custom Exceptions
│   ├── generator.py                      # Pipeline orchestrator
│   ├── llm.py                            # LLM class & vocab pre-filtering
│   ├── models.py                         # Pydantic schemas
│   ├── parser.py                         # File parsing & validation
│   ├── validator.py                      # Schema & type validation
│   └── writer.py                         # JSON output serialization
├── Makefile                              # Make shortcuts
├── pyproject.toml                        # Workspace configuration
└── README.md                             # Documentation
```

---

## Technical Specifications

### 1. JSON Prefix State Machine
The core validation is managed in `src/decoder.py` by `get_parser_state()`. It parses the generated JSON substring token-by-token and maps it to one of the following states:
*   `LITERAL`: Expecting a specific string literal (like `{`, `":`, `", "parameters": {`).
*   `FUNC_NAME`: Expecting characters matching one of the allowed function names.
*   `NUM_VALUE`: Expecting characters forming a valid integer, decimal, or scientific notation.
*   `STR_VALUE`: Expecting characters inside a quoted string value (allowing escape sequences).
*   `BOOL_VALUE`: Expecting the literal `true` or `false`.
*   `DONE`: The JSON structure is complete and closed (with `}}`).
*   `INVALID`: Syntactically incorrect JSON or violating schema definitions.

### 2. Logit Masking Optimization
To avoid scanning the entire 150k vocabulary on every token generation step:
*   **Pre-filtered Classes**: During initialization, `LLM.load_vocab()` filters candidate IDs for `number` (numeric characters), `boolean` (letters of `true`/`false`), `quote` (containing `"`), and `non-quote`.
*   **Suffix State Matching**: During generation:
    *   In the `LITERAL` state, we check if the candidate token matches the expected literal without running the parser unless the token is longer than the expected literal.
    *   In the `FUNC_NAME` state, we perform string prefix/split matches rather than full regex evaluations.
*   These optimizations reduce the generation time to ~1.5–2 seconds per token on standard CPUs.

---

## Installation & Setup

Ensure you have `uv` installed, which manages all workspace python environments:

```bash
# Sync virtual environment & download dependencies
make install
```

---

## Running & CLI Usage

By default, running `make run` processes the default input datasets:

```bash
make run
```

You can customize the input, output, and schema definition paths via CLI arguments:

```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calling_results.json
```

---

## Quality Assurance & Verification

The project complies with strict coding standards:

```bash
# Run both flake8 linting and mypy static typing checks
make lint
```

*   **Linting**: Verified using `flake8` to adhere to PEP 8 standards with zero warnings.
*   **Type Safety**: Verified using `mypy` with strict annotations and check flags (no `Any` leaks or untyped signatures).
