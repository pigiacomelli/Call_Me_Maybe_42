from src.parser import Parser
from src.debug.printer import print_header, print_section, print_success, print_error
from src.debug.report import report

def run_test() -> None:
    print_header("TEST 3 - Parser")
    try:
        print_section("Load functions_definition.json")
        functions = Parser.load_functions("data/input/functions_definition.json")
        for f in functions:
            print(f"Function Name: {f.name}")
            print(f"Description: {f.description}")
            print("Parameters:")
            for p_name, p_def in f.parameters.items():
                print(f"  - {p_name}: {p_def.type}")
            print(f"Return type: {f.returns.type}\n")
            
        print_section("Load function_calling_tests.json (Prompts)")
        prompts = Parser.load_prompts("data/input/function_calling_tests.json")
        for p in prompts:
            print(f"- {p.prompt}")
            
        print_success("Parser")
        report.pass_test("Parser")
    except Exception as e:
        print_error(f"Parser test failed: {e}")
        report.fail_test("Parser")
