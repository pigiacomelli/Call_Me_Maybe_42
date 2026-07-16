import numpy as np
from src.llm import LLM
from src.parser import Parser
from src.selector import Selector
from src.debug.printer import print_header, print_section, print_success, print_error
from src.debug.report import report

def run_test() -> None:
    print_header("NEW TEST - Selector Verbose")
    try:
        llm = LLM()
        selector = Selector(llm)
        vocab = llm.id_to_token
        
        functions = Parser.load_functions("data/input/functions_definition.json")
        prompt = "Add 265 and 345"
        
        context = selector._build_prompt(prompt, functions)
        input_ids = list(llm.encode(context))
        tokenized_functions = selector._tokenize_functions(functions)
        
        generated_ids = []
        step = 1
        
        while True:
            print(f"\n--- SELECTOR STEP {step} ---")
            current_generated_func = repr(''.join([vocab.get(i, '') for i in generated_ids]))
            print(f"Current generated function: {current_generated_func}")
            
            remaining = []
            eliminated = []
            for f in tokenized_functions:
                if f["token_ids"][:len(generated_ids)] == generated_ids:
                    remaining.append(f)
                else:
                    eliminated.append(f)
                    
            print("Remaining candidate functions:")
            for r in remaining:
                print(f"  - {r['name']}")
                
            if step > 1:
                print("Candidate eliminated? Yes" if eliminated else "Candidate eliminated? No")
                
            valid_tokens = selector._get_valid_tokens(generated_ids, tokenized_functions)
            print(f"Current valid tokens count: {len(valid_tokens)}")
            
            logits = llm.get_logits(input_ids)
            
            print("Current logits (Top 5):")
            top_before = np.argsort(logits)[-5:][::-1]
            for idx in top_before:
                print(f"  {repr(vocab.get(idx, '')):<15} {logits[idx]:.4f}")
                
            masked_logits = np.full(len(logits), -np.inf)
            for v in valid_tokens:
                masked_logits[v] = logits[v]
                
            print("Current masked logits (Top valid):")
            for v in valid_tokens:
                print(f"  {repr(vocab.get(v, '')):<15} {masked_logits[v]:.4f}")
                
            if not valid_tokens:
                print("No valid tokens! Breaking.")
                break
                
            selected_token = selector._select_next_token(logits, valid_tokens)
            selected_prob = logits[selected_token]
            print(f"\nSelected token: {repr(vocab.get(selected_token, ''))}")
            print(f"Probability (Logit): {selected_prob:.4f}")
            
            input_ids.append(selected_token)
            generated_ids.append(selected_token)
            
            if selector._is_complete_function(generated_ids, tokenized_functions):
                print(f"\nSelection complete! Final function: {current_generated_func + vocab.get(selected_token, '')}")
                break
            step += 1
            
        print_success("Selector Verbose")
        report.pass_test("Selector Verbose")
    except Exception as e:
        print_error(f"Selector Verbose test failed: {e}")
        report.fail_test("Selector Verbose")
