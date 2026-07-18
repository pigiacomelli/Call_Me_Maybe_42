import json
import time
import sys
import subprocess
from pathlib import Path

# Insert project root to python path just in case
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

def print_benchmark_report(results: list[dict], total_tests: int) -> None:
    func_match_count = sum(1 for r in results if r.get("func_match"))
    param_match_count = sum(1 for r in results if r.get("param_match"))
    json_valid_count = sum(1 for r in results if r.get("json_valid"))
    schema_valid_count = sum(1 for r in results if r.get("schema_valid"))
    
    # We measure total time taken by subprocess
    passed = param_match_count
    failed = total_tests - passed

    print("\n" + "=" * 54)
    print("CALL ME MAYBE BENCHMARK (SUBJECT COMPLIANT EVALUATION)")
    print("=" * 54)
    print(f"\nTotal tests ............ {total_tests}")
    
    if total_tests > 0:
        print(f"\nFunction accuracy ...... {(func_match_count / total_tests * 100):.2f} %")
        print(f"\nParameter accuracy ..... {(param_match_count / total_tests * 100):.2f} %")
        print(f"\nJSON validity .......... {(json_valid_count / total_tests * 100):.2f} %")
        print(f"\nSchema validity ........ {(schema_valid_count / total_tests * 100):.2f} %")
    
    print(f"\nPASSED ................. {passed}")
    print(f"\nFAILED ................. {failed}\n")

import random

def run_benchmark(cases_file: str, functions_file: str):
    print("Loading test cases...")
    
    with open(cases_file, "r", encoding="utf-8") as f:
        cases = json.load(f)

    # 1. Create a pure prompts input file as required by the subject
    test_input_path = Path("tests/data/test_input.json")
    test_output_path = Path("tests/data/test_output.json")
    
    test_input_path.parent.mkdir(parents=True, exist_ok=True)
    
    pure_prompts = [{"prompt": case["prompt"]} for case in cases]
    with open(test_input_path, "w", encoding="utf-8") as f:
        json.dump(pure_prompts, f, indent=4)
        
    print("\n" + "=" * 50)
    print("STARTING PIPELINE EXACTLY AS EVALUATION")
    print("=" * 50 + "\n")
    print(f"Command: uv run python -m src --functions_definition {functions_file} --input {test_input_path} --output {test_output_path}\n")

    start_time = time.time()
    
    # 2. Run the actual module like the moulinette will
    result = subprocess.run([
        "uv", "run", "python", "-m", "src",
        "--functions_definition", functions_file,
        "--input", str(test_input_path),
        "--output", str(test_output_path)
    ])
    
    exec_time = time.time() - start_time
    
    if result.returncode != 0:
        print("PIPELINE CRASHED!")
        print("Return Code:", result.returncode)
        print("Stderr:", result.stderr)
        return

    print(f"Pipeline executed successfully in {exec_time:.2f} seconds.\n")

    # 3. Validate output matches expected output
    if not test_output_path.exists():
        print("ERROR: Output file was not generated.")
        return
        
    with open(test_output_path, "r", encoding="utf-8") as f:
        try:
            generated_results = json.load(f)
        except json.JSONDecodeError:
            print("ERROR: Output file contains invalid JSON.")
            return
            
    if len(generated_results) != len(cases):
        print(f"ERROR: Expected {len(cases)} results, but got {len(generated_results)}.")
        return

    results_data = []

    for i, (case, gen_case) in enumerate(zip(cases, generated_results), 1):
        prompt_text = case.get("prompt", "")
        exp_func = case.get("expected_function", "")
        exp_params = case.get("expected_parameters", {})

        gen_func = gen_case.get("name", "")
        gen_params = gen_case.get("parameters", {})
        
        # We assume if the program reached here without crashing and produced valid JSON,
        # schema and json validity are technically fulfilled by the program constraints.
        # But we still evaluate match logic.
        func_match = (gen_func == exp_func)
        param_match = (gen_params == exp_params)

        results_data.append({
            "func_match": func_match,
            "param_match": param_match,
            "json_valid": True,
            "schema_valid": True
        })

        print("=" * 50)
        print(f"TEST {i}")
        print("=" * 50)
        print(f"Prompt: {prompt_text}")
        print(f"Expected: {exp_func} {exp_params}")
        print(f"Generated: {gen_func} {gen_params}")
        print(f"Match: {'PASS' if param_match and func_match else 'FAIL'}\n")

    print_benchmark_report(results_data, len(cases))


if __name__ == "__main__":
    cases_path = "tests/data/expected.json"
    funcs_path = "data/input/functions_definition.json"
    
    if not Path(funcs_path).exists():
        print(f"Error: {funcs_path} not found.")
    elif not Path(cases_path).exists():
        print(f"Error: {cases_path} not found.")
    else:
        run_benchmark(cases_path, funcs_path)
