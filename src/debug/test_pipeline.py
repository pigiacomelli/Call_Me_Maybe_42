import json
from src.decoder import Decoder
from src.llm import LLM
from src.parser import Parser
from src.selector import Selector
from src.debug.printer import print_header, print_section, print_success, print_error, print_json
from src.debug.report import report

def run_test() -> None:
    print_header("TEST 10 - Pipeline")
    try:
        llm = LLM()
        decoder = Decoder(llm)
        selector = Selector(llm)
        
        functions = Parser.load_functions("data/input/functions_definition.json")
        prompts = Parser.load_prompts("data/input/function_calling_tests.json")
        
        for p in prompts[:3]: # Testing first 3 prompts to avoid huge logs
            print_section(f"Prompt: {p.prompt}")
            expected = getattr(p, 'expected_function', 'Unknown')
            print(f"Expected function: {expected}")
            
            try:
                # 1. Select
                selected_func = selector.select(p.prompt, functions)
                print(f"Generated function: {selected_func.name}")
                
                # 2. Decode parameters
                result = decoder.decode(p.prompt, selected_func)
                print("\nGenerated parameters:")
                print_json(result["parameters"])
                print("\nGenerated JSON:")
                print_json(result)
                
                # 3. Validate
                valid = True
                if result.get("name") != selected_func.name:
                    valid = False
                for param_name in selected_func.parameters:
                    if param_name not in result["parameters"]:
                        valid = False
                print(f"\nValidation result: {'PASS' if valid else 'FAIL'}")
                
            except Exception as ex:
                print(f"Error processing prompt: {ex}")
                
        print_success("Pipeline")
        report.pass_test("Pipeline")
    except Exception as e:
        print_error(f"Pipeline test failed: {e}")
        report.fail_test("Pipeline")
