import numpy as np
from src.llm import LLM
from src.parser import Parser
from src.selector import Selector
from src.debug.printer import print_header, print_section, print_success, print_error
from src.debug.report import report

def run_test() -> None:
    print_header("TEST 4 - Selector")
    try:
        llm = LLM()
        selector = Selector(llm)
        vocab = llm.id_to_token
        
        functions = Parser.load_functions("data/input/functions_definition.json")
        prompt = "Add 40 and 2"
        
        print_section("Original prompt")
        print(prompt)
        
        context = selector._build_prompt(prompt, functions)
        print_section("Generated prompt sent to model")
        print(context)
        
        input_ids = list(llm.encode(context))
        print_section("Encoded IDs")
        print(input_ids)
        
        decoded_prompt = "".join([vocab.get(i, "") for i in input_ids])
        print_section("Decoded prompt")
        print(decoded_prompt)
        
        tokenized_functions = selector._tokenize_functions(functions)
        print_section("Tokenized function names")
        for f in tokenized_functions:
            print(f"{f['name']}: {f['token_ids']}")
            
        print_section("Generation Steps")
        generated_ids = []
        while True:
            logits = llm.get_logits(input_ids)
            valid_tokens = selector._get_valid_tokens(generated_ids, tokenized_functions)
            if not valid_tokens:
                print("No valid tokens found. Break.")
                break
                
            top_logits_idx = np.argsort(logits)[-5:][::-1]
            print("\n-- Step --")
            print(f"Current generated tokens: {generated_ids} -> {repr(''.join([vocab.get(i, '') for i in generated_ids]))}")
            print(f"Valid tokens: {valid_tokens}")
            print(f"Top 5 logits: {[(idx, logits[idx]) for idx in top_logits_idx]}")
            
            selected_token = selector._select_next_token(logits, valid_tokens)
            print(f"Selected token: {selected_token} -> {repr(vocab.get(selected_token, ''))}")
            
            input_ids.append(selected_token)
            generated_ids.append(selected_token)
            
            if selector._is_complete_function(generated_ids, tokenized_functions):
                selected_func_name = ""
                for f in tokenized_functions:
                    if generated_ids == f["token_ids"]:
                        selected_func_name = f["name"]
                print(f"Complete function found! -> {selected_func_name}")
                break
                
        print_success("Selector")
        report.pass_test("Selector")
    except Exception as e:
        print_error(f"Selector test failed: {e}")
        report.fail_test("Selector")
