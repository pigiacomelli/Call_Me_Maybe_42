*This project has been created as part of the 42 curriculum by pigiacomelli.*

# Call Me Maybe

## Description

Call Me Maybe translates natural-language requests into schema-valid function calls.
It uses the required `Qwen/Qwen3-0.6B` model to choose a function and to resolve
ambiguous arguments. Token-level constrained decoding limits every model decision to
values accepted by the selected function schema. The final JSON envelope is assembled
deterministically and validated with Pydantic before it is written.

Each output entry contains exactly:

```json
{
  "prompt": "Add 2 and 3",
  "name": "fn_add_numbers",
  "parameters": {
    "a": 2.0,
    "b": 3.0
  }
}
```

The implementation supports `string`, `number`, `integer`, and `boolean` parameter
types. JSON `number` values are serialized as floats, while `integer` values remain
integers so that both schema types stay distinct. It
does not import PyTorch, Transformers, Hugging Face, DSPy, Outlines, or similar
packages directly; model access is isolated behind the supplied `llm_sdk` package.

## Architecture

```mermaid
flowchart LR
    A[JSON prompts] --> B[Pydantic parser]
    C[Function definitions] --> B
    B --> D[LLM function selector]
    D --> E[Decoder facade]
    E --> E1[Prompt candidate builder]
    E1 --> E2[Constrained candidate selector]
    E --> E3[Constrained value generator]
    E3 --> E4[Value decoders]
    E3 -.-> E5[Trace observer]
    E3 -.-> E6[Recovery strategy]
    E --> F[Pydantic validator]
    F --> G[Deterministic JSON writer]
```

- `Parser` loads both input files into strict Pydantic models.
- `Selector` uses Qwen logits to choose only among the supplied function names.
- `Decoder` is a small facade that routes each parameter to a focused component.
- `candidate_builder` derives schema-compatible values that actually occur in the prompt.
- `SemanticCandidateSelector` decodes function arguments, regexes, and replacements
  through finite candidate tries.
- `ConstrainedValueGenerator` owns the token loop and exposes replaceable tracing and
  recovery extension points.
- `Validator` checks function names, required parameters, extra parameters, and types.
- `Writer` creates the destination directory and serializes valid JSON without prose.

## Instructions

Python 3.10 or newer and `uv` are required. Install the exact locked dependencies with:

```bash
make install
```

Run with the default files in `data/input/`:

```bash
make run
```

Run with explicit paths:

```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calls.json
```

Add `--trace` to display the selected function, the strategy and result for each
parameter, and each token accepted by the constrained parameter generator. The trace
is written to the terminal's diagnostic stream and does not change the generated JSON:

```bash
uv run python -m src --trace
```

Prompt-derived candidates and semantic candidates emit their constrained label tokens;
fallback schema generation emits the actual value tokens.

The output directory is generated at runtime and is intentionally excluded from Git.
To use Python's debugger or remove local caches:

```bash
make debug
make clean
```

## Constrained Decoding Algorithm

Function selection is performed by the LLM, not by keyword matching. Every available
function name is tokenized first. At each generation step, the selector retains only
tokens that continue at least one candidate name, masks all other logits, and chooses
the highest-scoring valid token. Generation stops only when the token sequence exactly
matches a supplied function name.

Parameter decoding is driven by the selected schema and never returns a value through a
separate direct-extraction path:

1. The candidate builder identifies values from the prompt that are compatible with the
   parameter type and role.
2. The LLM decodes one candidate label through a prefix trie. At every step, only tokens
   that continue an allowed label remain valid.
3. Each previous numeric argument consumes one matching occurrence in the request.
   Repeated numeric literals remain available for later arguments.
4. When no prompt candidate is available, a finite-state decoder for JSON numbers,
   integers, strings, or booleans restricts the vocabulary token by token.
5. Invalid-token logits are replaced with negative infinity, and generation ends only
   in a state accepted by the schema decoder.

Regular expressions and replacement strings use the same candidate-trie process with
semantic candidates such as numbers, vowels, or an explicit quoted expression. Even a
single candidate traverses its constrained token sequence; there is no
`ExactValueExtractor` or direct parameter-return path.

The JSON object itself is never requested as unconstrained free text. Python creates its
fixed keys and Pydantic validates the complete call against the chosen function before
serialization. This guarantees parseable JSON and schema-correct types whenever a call
is written.

## Design Decisions

- **Public SDK boundary:** application code uses only public `llm_sdk` methods for
  encoding, vocabulary access, and logits.
- **No direct heavyweight model dependency:** all model-framework details remain in
  the supplied SDK.
- **Strict models:** unknown input fields are rejected instead of being silently ignored.
- **Small decoders:** separate finite-state machines make type rules testable and easier
  to explain during peer review.
- **Composable orchestration:** candidate construction, constrained selection, token
  generation, tracing, and recovery have independent interfaces, keeping the main
  decoder small and making bonus features additive.
- **Deterministic output structure:** only semantic choices are delegated to the model;
  punctuation and JSON keys are constructed by the application.
- **Caching:** valid string-token sets and filtered numeric/boolean vocabularies are
  reused to reduce repeated full-vocabulary scans.
- **Graceful boundaries:** malformed or missing files, invalid schemas, inference
  failures, and output errors produce clear messages and a non-zero exit status.

## Performance Analysis

The final subject-sample benchmark was executed end to end with
`Qwen/Qwen3-0.6B` on CPU:

| Metric | Result |
| --- | ---: |
| Cases | 11 |
| Exact calls | 11/11 (100%) |
| Function accuracy | 100% |
| Parameter accuracy | 100% |
| Valid JSON | 100% |
| Schema validity | 100% |
| Elapsed time | 35.05 seconds |
| Subject limit | 300 seconds |

The measured run uses constrained candidate decoding for prompt values and finite-state
token decoding as its fallback; it does not use direct parameter extraction. Runtime
depends on CPU, memory pressure, and whether model files are already cached. The
detailed result is stored in `reports/subject_sample_results.json`.

## Challenges Faced

The small model initially produced plausible but incorrect regexes and replacement
strings. Two failures were especially visible: a numeric example became a literal number
pattern, and a vowel replacement confused the match pattern with the replacement value.
Constraining those decisions to named, prompt-derived candidates fixed the ambiguity.

Generating every parameter from the full type-compatible vocabulary preserved the
public result but took 116.41 seconds and reduced the private set to 7/11 because the
small model truncated a long number and hallucinated string continuations. Restricting
the model to prompt-derived, schema-compatible candidate tries restored 11/11 on both
sets while keeping every parameter on a decoding path. The final measured public run
completed in 35.05 seconds, below the five-minute limit.

Vocabulary handling was another source of complexity because byte-level BPE tokens are
not always directly readable Unicode. A local reversible byte-to-Unicode mapping decodes
the public vocabulary file without importing tokenizer internals.

## Testing Strategy

The test suite covers parsers, writers, Pydantic validation, function selection,
number/integer/boolean/string state machines, prompt-derived candidate construction,
semantic selection, token masking, tracing, and common
failure paths. Run all checks with:

```bash
uv run pytest -q
make lint
```

The current suite contains 71 passing tests. The benchmark invokes the real CLI in a
subprocess, reads the generated file, and independently measures JSON validity, function
accuracy, parameter accuracy, schema validity, exact accuracy, and elapsed time:

```bash
uv run python tests/benchmark.py \
  --cases tests/data/subject_expected.json \
  --profile subject-sample-11 \
  --performance-limit-seconds 300
```

Additional deterministic cases are available through `tests/generate_100_prompts.py`
to exercise varied names, signed and decimal numbers, quoted Unicode strings, and regex
substitutions.

An empty function list is rejected with a clear error. The required output schema has no
representation for a "no matching function" result, so prompts are otherwise resolved
to the best supplied function by the LLM rather than inventing a non-schema sentinel.

## Implemented Bonus Features

- **Performance optimizations:** reusable string-token caches, prefiltered numeric and
  boolean vocabularies, prompt-derived candidate tries, and deterministic forced-token
  continuation when only one constrained choice remains.
- **Comprehensive test suite:** 71 tests cover parsing, validation, serialization,
  selector behavior, every supported value decoder, masking, candidate edge cases,
  and error paths. End-to-end benchmarks additionally measure accuracy, schema
  validity, JSON validity, and runtime with the real model.
- **Generation visualization:** `--trace` displays the selected function, parameter
  strategy, token ID and text, partial value, and valid-token count in the terminal.

These are the only bonus items claimed as complete. Multi-model support, a fully
reimplemented tokenizer, nested argument schemas, and advanced retry-based recovery
are not claimed.

## Study Guide

`GUIA_DE_ESTUDO.md` is a detailed Portuguese companion covering the current code path,
LLM and Transformer fundamentals, tokenization, inference, constrained decoding,
function-calling security, testing, limitations, and defense questions.

## Resources

- [Python documentation](https://docs.python.org/3/)
- [Python `json` module](https://docs.python.org/3/library/json.html)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [NumPy documentation](https://numpy.org/doc/)
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Hugging Face generation strategies](https://huggingface.co/docs/transformers/generation_strategies)
- The supplied Call Me Maybe subject and `llm_sdk` package.

### Use of AI

AI assistance was used to review the implementation against the subject, identify edge
cases, propose tests, improve documentation, and investigate benchmark failures. The
resulting code was checked with unit tests, `flake8`, `mypy`, Pydantic validation, and
measured end-to-end benchmarks. AI was not used as a runtime dependency and does not
replace Qwen's required function-selection decision.
