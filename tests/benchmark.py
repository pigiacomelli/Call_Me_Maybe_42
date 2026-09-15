"""Run and record an end-to-end Call Me Maybe benchmark."""

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CASES = PROJECT_ROOT / "tests/data/expected.json"
DEFAULT_FUNCTIONS = PROJECT_ROOT / "data/input/functions_definition.json"
DEFAULT_INPUT = PROJECT_ROOT / "tests/data/test_input.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "tests/data/test_output.json"
DEFAULT_REPORT = PROJECT_ROOT / "reports/benchmark_results.json"


def _load_list(path: Path) -> list[dict[str, Any]]:
    """Load a JSON array containing objects."""

    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)

    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError(f"{path} must contain a JSON array of objects.")

    return value


def _matches_type(value: object, expected_type: str) -> bool:
    """Return whether a generated value matches a schema type."""

    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return False


def _schema_valid(
    generated: object,
    functions: dict[str, dict[str, Any]],
) -> bool:
    """Validate one generated call against its selected function schema."""

    if not isinstance(generated, dict):
        return False

    function = functions.get(generated.get("name"))
    parameters = generated.get("parameters")
    if function is None or not isinstance(parameters, dict):
        return False

    definitions = function.get("parameters")
    if not isinstance(definitions, dict) or set(parameters) != set(definitions):
        return False

    return all(
        isinstance(definition, dict)
        and _matches_type(value, str(definition.get("type", "")))
        for name, value in parameters.items()
        for definition in [definitions[name]]
    )


def _percentage(count: int, total: int) -> float:
    """Convert a count into a rounded percentage."""

    return round((count / total * 100) if total else 0.0, 2)


def _evaluate(
    cases: list[dict[str, Any]],
    generated: list[dict[str, Any]],
    function_definitions: list[dict[str, Any]],
    elapsed_seconds: float,
    profile: str,
    performance_limit_seconds: float | None,
) -> dict[str, Any]:
    """Compare generated calls with expected calls and build a report."""

    functions = {str(function["name"]): function for function in function_definitions}
    details: list[dict[str, Any]] = []

    for index, case in enumerate(cases):
        result = generated[index] if index < len(generated) else None
        json_valid = isinstance(result, dict)
        function_match = isinstance(result, dict) and result.get("name") == case.get(
            "expected_function"
        )
        parameter_match = isinstance(result, dict) and result.get(
            "parameters"
        ) == case.get("expected_parameters")
        schema_valid = _schema_valid(result, functions)
        passed = json_valid and function_match and parameter_match and schema_valid
        details.append(
            {
                "index": index + 1,
                "prompt": case.get("prompt"),
                "expected_function": case.get("expected_function"),
                "expected_parameters": case.get("expected_parameters"),
                "generated": result,
                "json_valid": json_valid,
                "function_match": function_match,
                "parameter_match": parameter_match,
                "schema_valid": schema_valid,
                "passed": passed,
            }
        )

    total = len(cases)
    function_matches = sum(item["function_match"] for item in details)
    parameter_matches = sum(item["parameter_match"] for item in details)
    schema_matches = sum(item["schema_valid"] for item in details)
    json_matches = sum(item["json_valid"] for item in details)
    passed = sum(item["passed"] for item in details)

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "profile": profile,
        "model": "Qwen/Qwen3-0.6B",
        "total_cases": total,
        "generated_cases": len(generated),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "performance_limit_seconds": performance_limit_seconds,
        "within_performance_limit": (
            elapsed_seconds <= performance_limit_seconds
            if performance_limit_seconds is not None
            else None
        ),
        "metrics": {
            "json_validity_percent": _percentage(json_matches, total),
            "function_accuracy_percent": _percentage(function_matches, total),
            "parameter_accuracy_percent": _percentage(parameter_matches, total),
            "schema_validity_percent": _percentage(schema_matches, total),
            "exact_accuracy_percent": _percentage(passed, total),
            "passed": passed,
            "failed": total - passed,
        },
        "cases": details,
    }


def _print_report(report: dict[str, Any]) -> None:
    """Print a concise human-readable benchmark summary."""

    metrics = report["metrics"]
    print("\nCALL ME MAYBE BENCHMARK")
    print("=" * 40)
    print(f"Cases:              {report['total_cases']}")
    print(f"Generated:          {report['generated_cases']}")
    print(f"Elapsed:            {report['elapsed_seconds']:.2f} s")
    print(f"JSON validity:      {metrics['json_validity_percent']:.2f}%")
    print(f"Function accuracy:  {metrics['function_accuracy_percent']:.2f}%")
    print(f"Parameter accuracy: {metrics['parameter_accuracy_percent']:.2f}%")
    print(f"Schema validity:    {metrics['schema_validity_percent']:.2f}%")
    print(f"Exact accuracy:     {metrics['exact_accuracy_percent']:.2f}%")
    print(f"Passed/failed:      {metrics['passed']}/{metrics['failed']}")


def run_benchmark(
    cases_path: Path,
    functions_path: Path,
    input_path: Path,
    output_path: Path,
    report_path: Path,
    profile: str,
    performance_limit_seconds: float | None,
) -> int:
    """Execute the real CLI pipeline and save its measured results."""

    cases = _load_list(cases_path)
    functions = _load_list(functions_path)
    prompts = [{"prompt": case["prompt"]} for case in cases]
    input_path.parent.mkdir(parents=True, exist_ok=True)
    input_path.write_text(
        json.dumps(prompts, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    command = [
        "uv",
        "run",
        "python",
        "-m",
        "src",
        "--functions_definition",
        str(functions_path),
        "--input",
        str(input_path),
        "--output",
        str(output_path),
    ]
    print("Running the end-to-end pipeline...")
    started = time.perf_counter()
    process = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.perf_counter() - started

    if process.returncode != 0:
        message = process.stderr.strip() or process.stdout.strip()
        print(f"Pipeline failed with exit code {process.returncode}: {message}")
        return process.returncode

    try:
        generated = _load_list(output_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Invalid pipeline output: {exc}")
        return 1

    report = _evaluate(
        cases,
        generated,
        functions,
        elapsed,
        profile,
        performance_limit_seconds,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _print_report(report)
    print(f"Detailed report: {report_path}")
    return 0


def parse_args() -> argparse.Namespace:
    """Parse benchmark path overrides."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--functions", type=Path, default=DEFAULT_FUNCTIONS)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--profile", default="internal-100")
    parser.add_argument("--performance-limit-seconds", type=float)
    return parser.parse_args()


def main() -> int:
    """Run the benchmark with command-line arguments."""

    args = parse_args()
    return run_benchmark(
        args.cases,
        args.functions,
        args.input,
        args.output,
        args.report,
        args.profile,
        args.performance_limit_seconds,
    )


if __name__ == "__main__":
    raise SystemExit(main())
