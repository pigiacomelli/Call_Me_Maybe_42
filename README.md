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
    E --> E1[Exact value extractor]
    E --> E2[Semantic candidate selector]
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
- `ExactValueExtractor` handles only structurally unambiguous prompt values.
- `SemanticCandidateSelector` constrains regex and replacement choices.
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
  --output data/output/function_calling_results.json
```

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

Parameter decoding is driven by the selected schema:

1. The parameter type selects a finite-state decoder for JSON numbers, integers,
   strings, or booleans. Regex semantics use a separate finite candidate selector.
2. The decoder tests vocabulary tokens against its current state and exposes only legal
   continuations.
3. Invalid-token logits are replaced with negative infinity.
4. The highest-scoring remaining token is appended to the context.
5. Generation ends only in a final state accepted by that parameter decoder.

For regular expressions and replacement strings, ambiguous requests are converted into
a small set of prompt-derived semantic candidates. The LLM then selects one candidate
through the same prefix-constrained process. Explicit quoted values and unambiguous
numbers can safely take a direct extraction path; this avoids unnecessary inference
without replacing the required LLM-based function selection.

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
- **Composable orchestration:** extraction, semantic candidate selection, token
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
| Elapsed time | 53.78 seconds |
| Subject limit | 300 seconds |

The direct extraction path and candidate short-circuit reduced the same benchmark from
342.10 seconds to 53.78 seconds, while preserving 11/11 exact results. Runtime depends
on CPU, memory pressure, and whether model files are already cached. The detailed result
is stored in `reports/subject_sample_results.json`.

An additional 100-case generalization benchmark completed with 100/100 exact calls,
100% schema-valid JSON, and a measured runtime of 424.37 seconds. This larger internal
suite is not the 11-case subject performance profile; it exercises more varied names,
signed and decimal numbers, Unicode strings, and regular expressions. Its detailed
result is stored in `reports/benchmark_results.json`.

## Challenges Faced

The small model initially produced plausible but incorrect regexes and replacement
strings. Two failures were especially visible: a numeric example became a literal number
pattern, and a vowel replacement confused the match pattern with the replacement value.
Constraining those decisions to named, prompt-derived candidates fixed the ambiguity.

The first accurate version reached 11/11 but exceeded five minutes. Profiling showed
that obvious values were still being generated token by token. Extracting only values
that are structurally unambiguous, returning a sole valid candidate immediately, and
caching token filters brought the measured runtime below the subject limit.

Vocabulary handling was another source of complexity because byte-level BPE tokens are
not always directly readable Unicode. A local reversible byte-to-Unicode mapping decodes
the public vocabulary file without importing tokenizer internals.

## Testing Strategy

The test suite covers parsers, writers, Pydantic validation, function selection,
number/integer/boolean/string state machines, semantic regex selection, direct
extraction, token masking, and common
failure paths. Run all checks with:

```bash
uv run pytest -q
make lint
```

The current suite contains 68 passing tests. The benchmark invokes the real CLI in a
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

## Implemented Bonus Features

- **Performance optimizations:** reusable string-token caches, prefiltered numeric and
  boolean vocabularies, deterministic extraction of unambiguous values, and immediate
  completion when only one constrained candidate remains.
- **Comprehensive test suite:** 68 tests cover parsing, validation, serialization,
  selector behavior, every supported value decoder, masking, extraction edge cases,
  and error paths. End-to-end benchmarks additionally measure accuracy, schema
  validity, JSON validity, and runtime with the real model.

These are the only bonus items claimed as complete. Multi-model support, a fully
reimplemented tokenizer, nested argument schemas, generation visualization, and
advanced retry-based recovery are not claimed.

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
